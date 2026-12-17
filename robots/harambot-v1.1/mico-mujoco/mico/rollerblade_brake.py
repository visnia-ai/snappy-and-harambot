"""Flat-floor braking curriculum from physically simulated skating states."""
from pathlib import Path
import numpy as np
import mujoco
from mico.rollerblade import RollerbladeEnv, skating_config

BANK = Path(__file__).parent / 'assets' / 'rollerblade_braking_starts.npz'


def braking_config(**overrides):
    cfg = skating_config(episode_seconds=6., vx_range=(0., 0.), vy_range=(0., 0.),
                         wz_range=(0., 0.), zero_command_prob=1., push_velocity=0.,
                         resample_seconds=(100., 100.))
    cfg.rewards = {**cfg.rewards, 'tracking_lin_vel': 30., 'tracking_ang_vel': 8.,
                   'forward_progress': 0., 'idle_motion': -150., 'orientation': -5.,
                   'stand_still': -.05, 'stride_pose': .1}
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise TypeError(key)
        setattr(cfg, key, value)
    if cfg.terrain != 'flat':
        raise ValueError('Braking training requires rigid flat ground')
    return cfg


def load_starts(model_id):
    with np.load(BANK) as bank:
        if str(bank['model_hash']) != model_id:
            raise ValueError('Regenerate braking starts for the current bearing model')
        return bank['qpos'].copy(), bank['qvel'].copy()


class BrakeRollerbladeEnv(RollerbladeEnv):
    def __init__(self, config=None, **kwargs):
        super().__init__(config=config or braking_config(), **kwargs)
        self.braking_qpos, self.braking_qvel = load_starts(self.model_id)

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        if self.fixed_command is None:
            index = int(self.np_random.integers(len(self.braking_qpos)))
            qpos, qvel = self.braking_qpos[index].copy(), self.braking_qvel[index].copy()
            yaw = self.data.qpos[3:7].copy()
            mujoco.mju_mulQuat(qpos[3:7], yaw, qpos[3:7].copy())
            w, x, y, z = yaw
            c, s = 1 - 2*(y*y+z*z), 2*(w*z+x*y)
            qvel[:2] = [c*qvel[0]-s*qvel[1], s*qvel[0]+c*qvel[1]]
            self.data.qpos[:], self.data.qvel[:] = qpos, qvel
            self.targets = qpos[self.act_qpos].copy()
            if self.guard is not None:
                self.guard.reset(self.targets)
            self._set_ctrl()
            mujoco.mj_forward(self.model, self.data)
            obs = self._obs()
        return obs, info
