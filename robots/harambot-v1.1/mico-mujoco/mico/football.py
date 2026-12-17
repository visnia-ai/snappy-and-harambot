"""Optional physical practice ball for evaluation and Studio, separate from robot CAD."""
import numpy as np
import mujoco
from mico.env import collision_options, use_bam_servos


def ball_start(env, radius):
    """Where the ball starts: 9 cm ahead of the right foot, on the floor. On rough ground it goes to the nearest spot
    (within 5 cm) where it rests on the plane clear of the caps by 1 mm, as one would set a ball down: dropped onto a
    cap's flank it rolled away untouched (up to 1.7 m), as nothing slows a rolling ball here (the floors' priority
    gives their contacts condim 3, without rolling friction)."""
    pos = env.data.geom_xpos[env.foot_geoms[1]].copy() + env._base_rotation() @ np.array([0., -.090, 0.])
    pos[2] = radius + .001
    if env.terrain_kind != 'rough':
        return pos
    caps = [g for g in env.floor_ids if (env.model.geom(g).name or '').startswith('cap_')]
    if caps:
        grid = np.arange(-.05, .0501, .0025)
        spots = pos + np.stack(np.meshgrid(grid, grid, [0.], indexing='ij'), -1).reshape(-1, 3)
        gap = (np.linalg.norm(spots[:, None] - env.data.geom_xpos[caps][None], axis=-1)
               - env.model.geom_size[caps, 0] - radius).min(axis=1)
        clear = np.flatnonzero(gap >= .001)
        if len(clear):
            return spots[clear[np.argmin(np.linalg.norm(spots[clear, :2] - pos[:2], axis=1))]]
    pos[2] += .008  # dropped from above the highest bump (the stress tests' heightfield; caps everywhere near)
    return pos


def place_ball(env, radius=.035, mass=.030):
    """Append a free ball for this rollout, preserving every robot body/joint index.

    Dimensions and contact parameters are explicit simulation assumptions for a
    lightweight practice ball. This does not change the CAD or the training robot.
    Call after reset, or again to position a fresh ball for the next strike.
    """
    if hasattr(env, 'ball_info'):
        geom, adr, _ = env.ball_info
        pos = ball_start(env, radius)
        env.data.qpos[adr:adr+7] = np.r_[pos, 1., 0., 0., 0.]
        dof = int(env.model.joint('ball_free').dofadr[0])
        env.data.qvel[dof:dof+6] = 0.
        mujoco.mj_forward(env.model, env.data)
        env.ball_info = (geom, adr, pos.copy())
        return env.ball_info
    # Cache this robot-only bank before appending the free ball coordinates.
    _ = env.fours
    from mico.terrain import spec_for
    # A controller handover changes the task config, but the existing world keeps its dimensions.
    extent = float(env.model.hfield_size[0, 1]) if env.model.nhfield else env.cfg.terrain_extent
    spec=spec_for(env._xml_path, env.terrain_model, extent)
    body=spec.worldbody.add_body(name='practice_ball')
    body.add_freejoint(name='ball_free')
    # contype 3: the robot (conaffinity 1) and every floor, the caps, tiles and rugs too (conaffinity 2).
    body.add_geom(name='ball',type=mujoco.mjtGeom.mjGEOM_SPHERE,size=[radius,0,0],mass=mass,
                  rgba=[.95,.95,.95,1],contype=3,conaffinity=1,condim=6,friction=[.5,.005,.001])
    model=spec.compile()
    collision_options(model)
    use_bam_servos(model,env.bam_act)
    # Keep the sampled robot's mass, friction, gain and damping randomisation.
    model.body_mass[:env.model.nbody]=env.model.body_mass
    model.geom_friction[:env.model.ngeom]=env.model.geom_friction
    model.geom_pos[:env.model.ngeom]=env.model.geom_pos
    model.geom_solref[:env.model.ngeom]=env.model.geom_solref
    model.geom_solimp[:env.model.ngeom]=env.model.geom_solimp
    model.dof_damping[:env.model.nv]=env.model.dof_damping
    model.dof_frictionloss[:env.model.nv]=env.model.dof_frictionloss
    mujoco.mj_setConst(model, mujoco.MjData(model))
    data=mujoco.MjData(model)
    data.mocap_pos[:] = env.data.mocap_pos
    data.mocap_quat[:] = env.data.mocap_quat
    data.qpos[:env.model.nq]=env.data.qpos
    data.qvel[:env.model.nv]=env.data.qvel
    data.time = env.data.time
    data.qacc_warmstart[:env.model.nv] = env.data.qacc_warmstart
    pos=ball_start(env, radius)
    adr=int(model.joint('ball_free').qposadr[0])
    data.qpos[adr:adr+7]=np.r_[pos,1.,0.,0.,0.]
    env._geom_kind=np.pad(env._geom_kind,(0,model.ngeom-env.model.ngeom))
    tail = np.r_[pos, 1., 0., 0., 0.]
    for name, q in env.keyframes.items():
        env.keyframes[name] = np.r_[q, tail]
    env.init_qpos = env.keyframes['walk_ready']
    for name, bank in env._banks.items():
        env._banks[name] = np.column_stack([bank, np.tile(tail, (len(bank), 1))])
    for ref in env.references.values():
        ref['qpos'] = np.column_stack([ref['qpos'], np.tile(tail, (len(ref['qpos']), 1))])
        ref['qvel'] = np.column_stack([ref['qvel'], np.zeros((len(ref['qvel']), 6))])
    env._nominal["damping"] = np.r_[env._nominal["damping"], model.dof_damping[env.model.nv:]]
    env.model,env.data=model,data
    env.set_config(env.cfg)
    env._set_ctrl()
    mujoco.mj_forward(model,data)
    env.ball_info = (model.geom('ball').id, adr, pos.copy())
    return env.ball_info
