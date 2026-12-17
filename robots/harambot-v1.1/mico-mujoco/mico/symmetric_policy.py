"""A walk policy that is left/right symmetric by construction: its action is the mean of the trained network's
action for the observation and the mirrored action for the mirrored observation (mico/mirror.py). Written
2026-12-03: the trained walk turned and drifted to a side when asked to go straight, training towards symmetry
failed twice (scripts/finetune_walk_cpu.py), and this needed no training.

The policy sees normalised observations, so it carries the run's normalisation (VecNormalize's mean and variance)
to mirror in raw units. A model saved with this policy loads wherever an SB3 run loads (Robot Studio, the skill
controller, the evaluation scripts): scripts/make_symmetric_policy.py makes one from a run. Only the deterministic
action is symmetric; sampling and training use the network as it is.
"""
from __future__ import annotations

import torch
from stable_baselines3.common.policies import ActorCriticPolicy

from mico.mirror import mirror_action, mirror_normalized_obs


class SymmetricPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        n = self.observation_space.shape[0]
        self.register_buffer("obs_mean", torch.zeros(n))
        self.register_buffer("obs_var", torch.ones(n))
        self.register_buffer("obs_epsilon", torch.tensor(1e-8))

    def set_normalization(self, norm) -> None:
        """norm: the run's VecNormalize."""
        self.obs_mean.copy_(torch.as_tensor(norm.obs_rms.mean, dtype=torch.float32))
        self.obs_var.copy_(torch.as_tensor(norm.obs_rms.var, dtype=torch.float32))
        self.obs_epsilon.fill_(float(norm.epsilon))

    def mean_action(self, obs: torch.Tensor) -> torch.Tensor:
        return self.action_net(self.mlp_extractor.forward_actor(self.extract_features(obs, self.pi_features_extractor)))

    def _predict(self, observation, deterministic: bool = False):
        if not deterministic:
            return super()._predict(observation, deterministic)
        mirrored = mirror_normalized_obs(observation, self.obs_mean, self.obs_var, float(self.obs_epsilon))
        return 0.5 * (self.mean_action(observation) + mirror_action(self.mean_action(mirrored)))
