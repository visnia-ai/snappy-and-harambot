"""Restore a selected SB3 checkpoint into the existing Brax network format, including normalization."""
import argparse
import copy
import json
import pickle
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mico.policy_export import HIDDEN, OBS_EPS, SB3Exporter
from mico.skills import load_policy


def convert(run, template):
    policy = load_policy(run)
    with template.open('rb') as stream:
        saved = pickle.load(stream)
    normalizer, actor, critic = copy.deepcopy(saved['params'])
    state = {k: v.cpu().numpy().copy() for k, v in policy.model.policy.state_dict().items()}
    p, v = actor['params'], critic['params']
    for i in range(len(HIDDEN)):
        p['MLP_0'][f'hidden_{i}'] = dict(kernel=state[f'mlp_extractor.policy_net.{2*i}.weight'].T,
                                       bias=state[f'mlp_extractor.policy_net.{2*i}.bias'])
        v[f'hidden_{i}'] = dict(kernel=state[f'mlp_extractor.value_net.{2*i}.weight'].T,
                               bias=state[f'mlp_extractor.value_net.{2*i}.bias'])
    p['Dense_0'] = dict(kernel=state['action_net.weight'].T, bias=state['action_net.bias'])
    p['std_logparam']['log_value'] = state['log_std']
    v[f'hidden_{len(HIDDEN)}'] = dict(kernel=state['value_net.weight'].T, bias=state['value_net.bias'])
    rms = policy.norm.obs_rms
    count = int(rms.count)
    normalizer = normalizer.replace(mean=np.asarray(rms.mean, dtype=np.float32),
        std=np.sqrt(rms.var + OBS_EPS).astype(np.float32),
        summed_variance=np.asarray(rms.var * count, dtype=np.float32),
        count=type(normalizer.count)(hi=np.uint32(count >> 32), lo=np.uint32(count & 0xffffffff)))
    params = (normalizer, actor, critic)
    exporter = SB3Exporter()
    exporter.load(params)
    for name, tensor in exporter.model.policy.state_dict().items():
        np.testing.assert_array_equal(tensor.numpy(), state[name])
    observations = np.random.default_rng(123).normal(size=(32, 69)).astype(np.float32)
    expected = policy.model.predict(policy.norm.normalize_obs(observations), deterministic=True)[0]
    actual = exporter.model.predict(exporter.norm.normalize_obs(observations), deterministic=True)[0]
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
    out = run / 'brax_params.pkl'
    if out.exists():
        raise FileExistsError(out)
    with out.open('wb') as stream:
        pickle.dump(dict(params=params, steps=int(policy.model.num_timesteps)), stream)
    (run / 'brax_import.json').write_text(json.dumps(dict(source=str(run / 'model.zip'),
        steps=int(policy.model.num_timesteps), normalized_action_max_error=float(np.max(np.abs(actual-expected)))), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--template', required=True, type=Path)
    a = p.parse_args()
    convert(a.run, a.template)
