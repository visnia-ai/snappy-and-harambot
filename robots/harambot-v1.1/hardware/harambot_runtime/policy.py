"""A policy exported from SB3 PPO: VecNormalize's observation scaling, the actor MLP (ELU), its mean action,
clipped to the action space, as `model.predict(norm.normalize_obs(obs), deterministic=True)` gives it.

A file with `mirror_obs_perm` is a left/right symmetric policy (mico/symmetric_policy.py): its action is the mean of
the network's action and its mirrored action for the mirrored observation, both rows in one pass."""
from __future__ import annotations

import numpy as np


def elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


class Policy:
    def __init__(self, data):
        n = int(data["n_layers"])
        self.weights = [np.asarray(data[f"w{i}"], dtype=np.float32) for i in range(n)]
        self.biases = [np.asarray(data[f"b{i}"], dtype=np.float32) for i in range(n)]
        self.obs_mean = np.asarray(data["obs_mean"], dtype=np.float64)
        self.obs_std = np.sqrt(np.asarray(data["obs_var"], dtype=np.float64) + float(data["obs_epsilon"]))
        self.clip_obs = float(data["clip_obs"])
        self.symmetric = "mirror_obs_perm" in data
        if self.symmetric:
            self.obs_perm, self.act_perm = (np.asarray(data[k], dtype=np.intp) for k in ("mirror_obs_perm", "mirror_act_perm"))
            self.obs_sign = np.asarray(data["mirror_obs_sign"], dtype=np.float64)
            self.act_sign = np.asarray(data["mirror_act_sign"], dtype=np.float32)

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        return np.clip((obs - self.obs_mean) / self.obs_std, -self.clip_obs, self.clip_obs).astype(np.float32)

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = self.normalize(obs)
        if self.symmetric:  # the mirror is taken in raw units, of the clipped observation, and not clipped again
            raw = x.astype(np.float64) * self.obs_std + self.obs_mean
            mirrored = (raw[self.obs_perm] * self.obs_sign - self.obs_mean) / self.obs_std
            x = np.stack([x, mirrored.astype(np.float32)])
            for w, b in zip(self.weights[:-1], self.biases[:-1]):
                x = elu(np.einsum("ij,bj->bi", w, x, optimize=False) + b)
            x = np.einsum("ij,bj->bi", self.weights[-1], x, optimize=False) + self.biases[-1]
            return np.clip(0.5 * (x[0] + x[1][self.act_perm] * self.act_sign), -1.0, 1.0)
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            x = elu(np.einsum("ij,j->i", w, x, optimize=False) + b)
        x = np.einsum("ij,j->i", self.weights[-1], x, optimize=False) + self.biases[-1]
        return np.clip(x, -1.0, 1.0)
