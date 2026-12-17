"""Make a left/right symmetric copy of a walk or run policy's run (mico/symmetric_policy.py) in a new run folder: the same network,
acting with the mean of its action and its mirrored action for the mirrored observation. The source run is not
changed.

    PYTHONPATH=. ../../../.venv/bin/python scripts/make_symmetric_policy.py --run runs/<run> --name <new run>
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--model-file", default="model.zip")
    p.add_argument("--norm-file", default="vecnormalize.pkl")
    p.add_argument("--name", required=True, help="new run folder under runs/")
    a = p.parse_args()

    from mico.skills import load_policy, run_task
    from mico.symmetric_policy import SymmetricPolicy

    task = run_task(a.run)
    if task not in ("walk", "run"):
        raise SystemExit("the mirror mapping is the gaits' (their clock, their commands): walk and run policies only")
    out = ROOT / "runs" / a.name
    if out.exists():
        raise SystemExit(f"{out} exists: choose a new name")
    source = load_policy(a.run, a.model_file, a.norm_file)
    model = source.model
    policy = SymmetricPolicy(model.observation_space, model.action_space, model.lr_schedule, **model.policy_kwargs)
    missing, unexpected = policy.load_state_dict(model.policy.state_dict(), strict=False)
    if unexpected or set(missing) - {"obs_mean", "obs_var", "obs_epsilon"}:
        raise SystemExit(f"the networks differ: missing {missing}, unexpected {unexpected}")
    policy.set_normalization(source.norm)
    policy.set_training_mode(False)
    model.policy, model.policy_class = policy, SymmetricPolicy
    out.mkdir(parents=True)
    model.save(out / "model.zip")
    shutil.copy(a.run / a.norm_file, out / "vecnormalize.pkl")
    (out / "task.json").write_text(json.dumps({"task": task}))
    (out / "symmetric.json").write_text(json.dumps(dict(source=f"{a.run.name}/{a.model_file}", policy="mico.symmetric_policy.SymmetricPolicy",
                                                        note="deterministic action = mean of the action and the mirrored action for the mirrored observation"), indent=1))
    for f in ("config.json", "training_args.json"):
        if (a.run / f).exists():
            shutil.copy(a.run / f, out / f)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
