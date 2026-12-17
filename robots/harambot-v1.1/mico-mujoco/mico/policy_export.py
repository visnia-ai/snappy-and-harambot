"""Brax PPO policies (GPU training, scripts/train_mjx.py) saved in the SB3 format of scripts/train.py.

The networks are built to match SB3's MlpPolicy exactly (same layers, ELU, Gaussian with a learned
state-independent log std), and Brax's observation normaliser computes (obs - mean) / sqrt(var + 1e-8)
like VecNormalize, so model.zip + vecnormalize.pkl run in play.py and the studio unchanged.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path

import numpy as np

HIDDEN = (256, 256, 128)
LOG_STD_INIT = -1.0
OBS_EPS = 1e-8  # VecNormalize's epsilon, used as Brax's normalize_observations_std_eps


def network_factory(init_std: float = math.exp(LOG_STD_INIT)):
    """Brax PPO networks with the architecture of scripts/train.py; init_std: initial action noise."""
    import jax
    from brax.training.agents.ppo import networks as ppo_networks
    from flax import linen

    return functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=HIDDEN,
        value_hidden_layer_sizes=HIDDEN,
        activation=linen.elu,
        distribution_type="normal",
        noise_std_type="log",
        init_noise_std=init_std,
        # Mean actions start near 0, i.e. at the default pose, as in SB3 (action_net gain 0.01). Brax's default
        # init gives mean actions of +-0.5 or so: harmless for walk (0.3 rad per unit) but +-1 rad on every joint
        # for getup and posture, which throws the robot to the floor before it can learn anything.
        mean_kernel_init_fn=jax.nn.initializers.variance_scaling,
        mean_kernel_init_kwargs={"scale": 1e-4, "mode": "fan_in", "distribution": "uniform"},
    )


class SB3Exporter:
    """Writes (normalizer, policy, value) Brax params as an SB3 PPO zip and a VecNormalize pickle."""

    def __init__(self):
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        from mico.env import MicoWalkEnv, TaskConfig

        venv = DummyVecEnv([lambda: MicoWalkEnv(config=TaskConfig(randomize=False, obs_noise=0.0))])
        self.model = PPO("MlpPolicy", venv, n_steps=64, batch_size=64, device="cpu",
                         policy_kwargs=dict(net_arch=dict(pi=list(HIDDEN), vf=list(HIDDEN)),
                                            activation_fn=torch.nn.ELU, log_std_init=LOG_STD_INIT))
        # Brax does not clip normalised observations.
        self.norm = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=1e6, epsilon=OBS_EPS)

    def load(self, params) -> None:
        import torch

        normalizer, policy, value = params
        p, v = policy["params"], value["params"]
        t = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float32))  # noqa: E731
        state = {}
        for i in range(len(HIDDEN)):
            layer = p["MLP_0"][f"hidden_{i}"]
            state[f"mlp_extractor.policy_net.{2 * i}.weight"] = t(layer["kernel"]).T
            state[f"mlp_extractor.policy_net.{2 * i}.bias"] = t(layer["bias"])
            layer = v[f"hidden_{i}"]
            state[f"mlp_extractor.value_net.{2 * i}.weight"] = t(layer["kernel"]).T
            state[f"mlp_extractor.value_net.{2 * i}.bias"] = t(layer["bias"])
        state["action_net.weight"], state["action_net.bias"] = t(p["Dense_0"]["kernel"]).T, t(p["Dense_0"]["bias"])
        out = v[f"hidden_{len(HIDDEN)}"]
        state["value_net.weight"], state["value_net.bias"] = t(out["kernel"]).T, t(out["bias"])
        state["log_std"] = t(p["std_logparam"]["log_value"])
        missing, unexpected = self.model.policy.load_state_dict(state, strict=False)
        assert not unexpected and all("features_extractor" in k for k in missing), (missing, unexpected)

        std = np.asarray(normalizer.std, dtype=np.float64)
        self.norm.obs_rms.mean = np.asarray(normalizer.mean, dtype=np.float64)
        self.norm.obs_rms.var = np.maximum(std**2 - OBS_EPS, 0.0)
        count = normalizer.count
        self.norm.obs_rms.count = float(count.to_numpy() if hasattr(count, "to_numpy") else np.asarray(count))

    def save(self, params, model_path: Path, norm_path: Path, num_timesteps: int = 0) -> None:
        self.load(params)
        self.model.num_timesteps = int(num_timesteps)
        self.model.save(model_path)
        self.norm.save(str(norm_path))
