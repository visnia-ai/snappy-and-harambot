"""Harambot monkey robot: MuJoCo model and walking environment."""

from gymnasium.envs.registration import register

from mico.env import MicoWalkEnv, WalkConfig

register(id="MicoWalk-v0", entry_point="mico.env:MicoWalkEnv")

__all__ = ["MicoWalkEnv", "WalkConfig"]
