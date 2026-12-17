"""Faster two-leg skating curriculum; the reviewed one-leg policy stays separate."""
from mico.env import MicoWalkEnv
from mico.rollerblade import RollerbladeEnv, skating_config


def fast_skating_config(**overrides):
    cfg = skating_config()
    cfg.vx_range = (.14, .36)
    cfg.wz_range = (-.25, .25)
    cfg.rewards = {**cfg.rewards, 'tracking_lin_vel': 10., 'tracking_ang_vel': 12.,
                   'forward_progress': 6., 'idle_motion': -20.}
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise TypeError(key)
        setattr(cfg, key, value)
    if cfg.terrain != 'flat':
        raise ValueError('Rollerblading currently requires flat ground')
    return cfg


class FastRollerbladeEnv(RollerbladeEnv):
    def __init__(self, config=None, **kwargs):
        super().__init__(config=config or fast_skating_config(), **kwargs)

    def _sample_command(self):
        MicoWalkEnv._sample_command(self)
        if self.fixed_command is None:
            self.command[1] = 0.
            self.command[2] = self.np_random.choice([-.25, 0., 0., 0., 0., 0., 0., .25]) if self.command[0] > .01 else 0.
