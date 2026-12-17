"""Left/right mirror of the walk's observations and actions (the robot's frame: +x left, -y forward, +z up), for
training on mirrored samples so the gait cannot favour one side (2026-12-03: the walk turned while asked to go
straight, to a side that changed from checkpoint to checkpoint).

A mirrored robot swaps its left and right joints; every joint angle changes sign except the neck's pitch
(tests/test_mirror.py checks this against the model's kinematics). The gait clock moves on half a cycle, since the
left foot's stance becomes the right's.
"""
from __future__ import annotations

import numpy as np

from mico.env import ACT_JOINTS, OBS_DIM


def _swap(name: str) -> str:
    return name.replace("left", "\0").replace("right", "left").replace("\0", "right")


JOINT_PERM = np.array([ACT_JOINTS.index(_swap(n)) for n in ACT_JOINTS])  # mirrored[i] = sign[i] * x[perm[i]]
JOINT_SIGN = np.array([1.0 if n == "neck_pitch" else -1.0 for n in ACT_JOINTS])

_n = len(ACT_JOINTS)
# gyro (a rotation: x kept), gravity (a direction: x flipped), command (forward, left, yaw), then the joint blocks
# (angles, speeds, last action), the clock's sine and cosine, the goal input.
OBS_PERM = np.r_[0:9, 9 + JOINT_PERM, 9 + _n + JOINT_PERM, 9 + 2 * _n + JOINT_PERM, OBS_DIM - 3 : OBS_DIM]
OBS_SIGN = np.r_[[1.0, -1.0, -1.0], [-1.0, 1.0, 1.0], [1.0, -1.0, -1.0], JOINT_SIGN, JOINT_SIGN, JOINT_SIGN,
                 [-1.0, -1.0, 1.0]]


def mirror_action(action):
    """Works on numpy arrays and torch tensors, last axis the 19 joints."""
    return action[..., JOINT_PERM] * _like(action, JOINT_SIGN)


def mirror_obs(obs):
    """Raw (not normalised) observations, last axis OBS_DIM."""
    return obs[..., OBS_PERM] * _like(obs, OBS_SIGN)


def mirror_normalized_obs(obs, mean, var, epsilon: float = 1e-8):
    """Observations normalised as VecNormalize does, (obs - mean) / sqrt(var + epsilon): mirrored in raw units and
    normalised again. mean, var: arrays or tensors like obs."""
    scale = (var + epsilon) ** 0.5
    return (mirror_obs(obs * scale + mean) - mean) / scale


def _like(x, values: np.ndarray):
    if isinstance(x, np.ndarray):
        return values.astype(x.dtype)
    import torch

    return torch.as_tensor(values, dtype=x.dtype, device=x.device)
