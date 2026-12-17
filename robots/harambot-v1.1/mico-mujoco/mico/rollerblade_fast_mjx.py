"""GPU command sampler for the faster two-leg skating curriculum."""
import jax
import jax.numpy as jnp
from mico.mjx_env import MicoWalkMjx
from mico.rollerblade_mjx import RollerbladeMjx


class FastRollerbladeMjx(RollerbladeMjx):
    def _sample_command(self, key):
        command = MicoWalkMjx._sample_command(self, key)
        turn = jax.random.choice(jax.random.fold_in(key, 432), jnp.array([-.25, 0., 0., 0., 0., 0., 0., .25]))
        return command.at[1].set(0.).at[2].set(jnp.where(command[0] > .01, turn, 0.))
