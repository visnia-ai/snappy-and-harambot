"""GPU braking starts; all changes to root state occur only at episode reset."""
import jax
import jax.numpy as jnp
import mujoco
from mico.mjx_env import quat_mul
from mico.rollerblade_mjx import RollerbladeMjx
from mico.rollerblade_brake import load_starts
from mico.env import model_hash
from mico.rollerblade import SKATING_XML


class BrakeRollerbladeMjx(RollerbladeMjx):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # The bank stamp is taken before BAM replaces position actuators with torques.
        qpos, qvel = load_starts(model_hash(mujoco.MjModel.from_xml_path(str(SKATING_XML))))
        self.braking_qpos, self.braking_qvel = jnp.asarray(qpos), jnp.asarray(qvel)

    def initial_pose(self, qpos, qvel, command, rng):
        index = jax.random.randint(jax.random.fold_in(rng, 773), (), 0, len(self.braking_qpos))
        pose, velocity = self.braking_qpos[index], self.braking_qvel[index]
        yaw = qpos[3:7]
        pose = pose.at[3:7].set(quat_mul(yaw, pose[3:7]))
        w, x, y, z = yaw
        c, s = 1 - 2*(y*y+z*z), 2*(w*z+x*y)
        velocity = velocity.at[:2].set(jnp.stack([c*velocity[0]-s*velocity[1], s*velocity[0]+c*velocity[1]]))
        return pose, velocity

    def _sample_command(self, key):
        return jnp.zeros(3)
