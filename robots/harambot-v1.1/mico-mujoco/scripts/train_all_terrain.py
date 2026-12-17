"""Run a frozen, provenance-tracked multi-terrain campaign sequentially on one assigned GPU.

The manifest supplies all host, GPU and resume choices. Evaluations use CPU MuJoCo and may
run alongside the next GPU job. Existing policies and run directories are never overwritten.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(value, indent=2)); tmp.replace(path)


def evaluate_job(job, campaign):
    name = job['name']; run = ROOT/'runs'/name
    log = (run/'evaluation.log').open('w')
    return subprocess.Popen([sys.executable, __file__, str(campaign), '--evaluate', name], cwd=ROOT,
                            env={**os.environ, 'JAX_PLATFORMS':'cpu', 'CUDA_VISIBLE_DEVICES':''}, stdout=log, stderr=subprocess.STDOUT)


def evaluate_checkpoints(job, campaign):
    run = ROOT/'runs'/job['name']
    baseline = ROOT/'runs'/job['resume']
    models = [(baseline, None, run/'baseline_all_terrain.json')]
    checkpoints = sorted(run.glob('ckpt_*_steps.zip'), key=lambda p: int(p.name.split('_')[1]))
    models += [(run, p.name, run/f'evaluation_{p.name.split("_")[1]}.json') for p in checkpoints]
    for folder, model, output in models:
        cmd = [sys.executable, 'scripts/eval_all_terrain.py', str(folder), '--seeds', '4', '--output', str(output)]
        if model: cmd += ['--model', model]
        subprocess.run(cmd, cwd=ROOT, check=True)
    reports = [json.loads(output.read_text()) for _,_,output in models]
    def score(report):
        # Use strict success everywhere; chest reach and gesture are both reported, but reach is mechanically limited.
        rates = [v['passed']/v['trials'] for v in report['surfaces'].values()]
        if report['task'] == 'chest_beat':
            rates = [report['gesture_surfaces'][t]/report['surfaces'][t]['trials'] for t in report['surfaces']]
        return (min(rates), sum(rates))
    best = max(range(len(reports)), key=lambda i: score(reports[i]))
    write(run/'selection_review.json', dict(baseline=reports[0]['surfaces'], recommended=reports[best]['policy_file'],
        baseline_retained=best==0, candidates=[dict(policy=r['policy_file'], surfaces=r['surfaces'], score=score(r)) for r in reports],
        note='Evaluation only; the existing selected Studio policies have not been replaced.'))


def main():
    p = argparse.ArgumentParser(); p.add_argument('manifest',type=Path); p.add_argument('--evaluate')
    a = p.parse_args(); campaign = a.manifest.resolve(); manifest = json.loads(campaign.read_text())
    if a.evaluate:
        return evaluate_checkpoints(next(j for j in manifest['jobs'] if j['name']==a.evaluate), campaign)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(manifest['gpu']), XLA_PYTHON_CLIENT_MEM_FRACTION=str(manifest['memory_fraction']),
        JAX_COMPILATION_CACHE_DIR=manifest['jax_cache'], PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    status_path = campaign.parent/'status.json'
    state = dict(started=stamp(), controller_pid=os.getpid(), status='running', jobs=[])
    write(status_path,state); evaluations=[]
    for job in manifest['jobs']:
        run = ROOT/'runs'/job['name']; run.mkdir(exist_ok=False)
        cmd = [sys.executable,'-u','scripts/train_mjx.py','--task',job['task'],'--terrain','mixed',
            '--name',job['name'],'--resume',str(ROOT/'runs'/job['resume']), '--total-steps',str(job['steps']),
            '--eval-every','10000000','--n-envs','8192','--seed','0',*job.get('extra',[])]
        record = dict(name=job['name'],task=job['task'],status='training',started=stamp())
        state['jobs'].append(record); write(status_path,state)
        with (run/'train.log').open('w') as log:
            proc = subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            metadata = dict(host=manifest['host'],user=manifest['user'],gpu=manifest['gpu'],pid=proc.pid,
                start_time=stamp(),command=cmd,frozen_source=str(ROOT),manifest_sha256=hashlib.sha256(campaign.read_bytes()).hexdigest(),
                source_hashes=manifest['source_hashes'],resume=job['resume'],resume_sha256=job['resume_sha256'])
            write(run/'remote.json',metadata); (run/'remote.pid').write_text(str(proc.pid))
            record['pid']=proc.pid; write(status_path,state)
            print(f'{stamp()} training {job["name"]} pid={proc.pid}',flush=True)
            rc=proc.wait()
        record.update(training_returncode=rc,training_finished=stamp(),status='evaluating' if rc==0 else 'training_failed')
        write(status_path,state)
        if rc==0 and (run/'model.zip').exists(): evaluations.append((record,evaluate_job(job,campaign)))
    for record,proc in evaluations:
        rc=proc.wait(); record.update(evaluation_returncode=rc,status='evaluated' if rc==0 else 'evaluation_failed')
        write(status_path,state)
    state.update(status='complete' if all(r['status']=='evaluated' for r in state['jobs']) else 'needs_review',finished=stamp())
    write(status_path,state)


if __name__ == '__main__': main()
