"""MicoWalkEnv on the GPU: the same tasks (walk, getup, posture, somersault, knuckle_walk) in MJX, for Brax PPO with
thousands of envs.

Mirrors mico/env.py step for step: start states, observations, rewards, command and posture-goal changes,
pushes, termination and domain randomisation drawn at every reset. A policy trained here therefore runs unchanged in
MicoWalkEnv, the studio and play.py (scripts/train_mjx.py saves it in the SB3 format).
tests/test_mjx_env.py checks that both envs agree.

Differences from the CPU env: float32, MJX's contact generation, and (optionally) fewer
constraint-solver iterations, set with `solver_iterations` for speed.

Two physics backends (`impl`): "jax" (MJX in pure JAX) and "warp" (MuJoCo Warp, NVIDIA's GPU kernels,
much faster on contacts and the constraint solver). Warp keeps one contact list for all envs, so floor
contacts are read from contact sensors added to the model (`model_with_contact_sensors`) instead.
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from brax.envs.base import Env, State, Wrapper
from brax.envs.wrappers.training import EpisodeWrapper, VmapWrapper
from mujoco import mjx

from mico.env import CYCLIC_TASKS, MOTION_TASKS, ROLL_TASKS, RESIDUAL_TASKS, REFERENCE_TASKS, ARM_JOINTS, LEG_JOINTS, SCENE_XML, MicoWalkEnv, TaskConfig, collision_options, runtime_limit_targets, target_jitter, use_bam_servos
from mico.servo import current_reward, friction, motor_torque, supply_current

CONTACT_KINDS = ("left", "right", "fatal", "undesired", "head", "left_hand", "right_hand")  # MicoWalkEnv._contacts


def contact_groups(ref: MicoWalkEnv) -> dict[str, list[int]]:
    """Geoms whose floor contacts each kind counts ("undesired" without the hands, which count on their own)."""
    hands = [int(g) for g in ref.hand_geoms]
    return {"left": np.flatnonzero(ref._geom_kind[:-1] == 1).tolist(), "right": np.flatnonzero(ref._geom_kind[:-1] == 2).tolist(), "fatal": sorted(ref.fatal_geoms),
            "undesired": sorted(set(np.flatnonzero(ref._geom_kind[:-1] == 4)) - set(hands)), "head": [ref.head_geom],
            "left_hand": hands[:1], "right_hand": hands[1:]}


def quat_mul(a: jax.Array, b: jax.Array) -> jax.Array:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return jnp.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def model_with_contact_sensors(ref: MicoWalkEnv, xml_path: str | Path) -> tuple[mujoco.MjModel, dict[str, list[int]]]:
    """The model plus one contact sensor (number of contacts with the floor) per geom that matters for
    MicoWalkEnv._contacts, with the env's collision options (mico.env.collision_options); returns it with the
    sensordata addresses of each kind. The sensors are appended, so every other index (bodies, joints, geoms, the IMU sensors)
    is unchanged."""
    m = ref.model
    groups = contact_groups(ref)
    from mico.terrain import spec_for
    spec = spec_for(xml_path, ref.cfg.terrain, ref.cfg.terrain_extent)
    # One sensor per robot geom and floor: a geom for the plane and the heightfields; for the tiled floor its
    # bodies (the fixed tiles, each rug), since a sensor per tile would be hundreds.
    refs, seen = [], set()
    for floor in ref.floor_ids:
        body = int(m.geom_bodyid[floor])
        if body == 0:
            refs.append((mujoco.mjtObj.mjOBJ_GEOM, m.geom(floor).name))
        elif body not in seen:
            seen.add(body)
            refs.append((mujoco.mjtObj.mjOBJ_BODY, m.body(body).name))
    for reftype, refname in refs:
        for g in sorted({g for geoms in groups.values() for g in geoms}):
            sensor = spec.add_sensor(name=f"floor_contact_{refname}_{m.geom(g).name}", type=mujoco.mjtSensor.mjSENS_CONTACT,
                                     objtype=mujoco.mjtObj.mjOBJ_GEOM, objname=m.geom(g).name,
                                     reftype=reftype, refname=refname)
            sensor.intprm[0] = 1 << int(mujoco.mjtConDataField.mjCONDATA_FOUND)  # data="found": number of contacts
            sensor.intprm[1], sensor.intprm[2] = 0, 1  # no reduction, num=1
    out = spec.compile()
    collision_options(out)
    adr = lambda g, name: int(out.sensor_adr[out.sensor(f"floor_contact_{name}_{m.geom(g).name}").id])  # noqa: E731
    return out, {k: [adr(g, name) for g in geoms for _, name in refs] for k, geoms in groups.items()}


# Keys of State.info that belong to the env (the Brax wrappers add their own).
ENV_INFO = ("rng", "dr", "step", "phase", "command", "next_resample", "next_push", "last_action",
            "feet_air_time", "last_contact", "style_ref", "goal", "next_goal", "ref_t", "rotation", "pitch")


class MicoWalkMjx(Env):
    def __init__(self, config: TaskConfig | None = None, xml_path: str | Path = SCENE_XML,
                 solver_iterations: int | None = None, ls_iterations: int | None = None,
                 impl: str = "jax", max_envs: int = 8192, contacts_per_env: int = 32, constraints_per_env: int = 160,
                 ref_factory=MicoWalkEnv):
        """impl="warp": `max_envs` (the largest batch it will run) sizes Warp's contact buffer, which is shared by
        all envs; a robot standing has 8 contacts, one lying on the floor up to ~30."""
        self.cfg = cfg = config or TaskConfig()
        ref = ref_factory(config=cfg, xml_path=xml_path)  # indices and constants, shared with the CPU env
        self.impl = impl
        self.bam = ref.servo == "bam"
        if self.bam and impl != "warp":
            raise ValueError("the BAM servo model needs impl='warp' (or TaskConfig(servo='position'))")
        if impl == "warp":
            m, self.contact_adr = model_with_contact_sensors(ref, xml_path)
            if self.bam:
                use_bam_servos(m, ref.bam_act)  # as in the CPU env (this model is compiled anew)
        else:
            m = ref.model
        if solver_iterations:
            m.opt.iterations = solver_iterations
        if ls_iterations:
            m.opt.ls_iterations = ls_iterations
        self.mj_model = m
        self.sys = mjx.put_model(m, impl=impl)
        self._data_kwargs = (dict(impl="warp", naconmax=contacts_per_env * max_envs, njmax=constraints_per_env)
                             if impl == "warp" else {})
        self.n_substeps, self.dt, self.max_steps = ref.n_substeps, ref.dt, ref.max_steps
        self._obs_size = ref.observation_space.shape[0]
        self._action_size = ref.action_space.shape[0]

        f = lambda x, dtype=jnp.float32: jnp.asarray(x, dtype=dtype)  # noqa: E731
        self.init_qpos = f(ref.init_qpos)
        self.leg_qpos, self.leg_qvel = f(ref.leg_qpos, jnp.int32), f(ref.leg_qvel, jnp.int32)
        self.act_ids = f(ref.act_ids, jnp.int32)
        self.act_qpos, self.act_qvel = f(ref.act_qpos, jnp.int32), f(ref.act_qvel, jnp.int32)
        self.style_qpos = f(ref.style_qpos, jnp.int32)
        self.default_ctrl, self.default_leg = f(ref.default_ctrl), f(ref.default_leg)
        self.default_act, self.default_style = f(ref.default_act), f(ref.default_style)
        self.ctrl_lo, self.ctrl_hi, self.force_max = f(ref.ctrl_lo), f(ref.ctrl_hi), f(ref.force_max)
        self.hip_roll_idx = f(ref.hip_roll_idx, jnp.int32)
        self.action_scales = f(ref.action_scales)
        self.keyframes = {k: f(v) for k, v in ref.keyframes.items()}
        unused = np.zeros((1, ref.model.nq))  # (a bank no start state draws from isn't loaded or made)
        self.fallen = f(ref.fallen if "fallen" in ref._init_names else unused)
        self.squats = f(ref.squats if "squat" in ref._init_names else unused)
        run_qpos, run_qvel = ref.run_states if "run" in ref._init_names else (unused, np.zeros((1, ref.model.nv)))
        self.run_qpos, self.run_qvel = f(run_qpos), f(run_qvel)
        self.run_stop_commands = f(np.asarray(ref.cfg.run_stop_commands, dtype=float))
        self.init_names, self.init_probs = ref._init_names, f(ref._init_probs)
        self.goal_act, self.goal_height, self.goal_gravity = f(ref.goal_act), f(ref.goal_height), f(ref.goal_gravity)
        self.ref_qpos, self.ref_act = f(ref.ref_qpos), f(ref.ref_act)
        self.ref_height, self.ref_gravity, self.ref_turned = f(ref.ref_height), f(ref.ref_gravity), f(ref.ref_turned)
        self.ref_qvel = f(ref.ref_qvel)
        self.ref_limbs = f(ref.ref_limbs)
        self.ref_steps, self.ref_duration = len(ref.ref_qpos), ref.ref_duration
        self.ref_intro_steps, self.ref_cycle_duration = ref.ref_intro_steps, ref.ref_cycle_duration
        self.pushup_leg_qpos = f([m.joint(s + '_' + n).qposadr[0]
                                 for s in ('left', 'right') for n in ('knee', 'hip_pitch')], jnp.int32)
        self.ref_roll_steps, self.ref_feet_up = ref.ref_roll_steps, f(ref.ref_feet_up)
        self.foot_geoms = f(ref.foot_geoms, jnp.int32)
        self.robot_body_ids = f(ref.robot_body_ids, jnp.int32)
        self.robot_body_mass = f(m.body_mass[ref.robot_body_ids])
        self.bam_pos, self.posact_pos = f(ref.bam_pos, jnp.int32), f(ref.posact_pos, jnp.int32)
        self.bam_act, self.bam_qpos, self.bam_dof = (f(ref.bam_act, jnp.int32), f(ref.bam_qpos, jnp.int32),
                                                     f(ref.bam_dof, jnp.int32))
        self.posact_ids = f(ref.act_ids[ref.posact_pos], jnp.int32)
        self.force_max = f(ref.force_max)  # BAM servos: stall torque
        self.bam_gain_idx = np.asarray(ref.bam_act)  # actuator indices into kp_scale
        self.bam_damping_idx = np.asarray(ref.bam_dof) - 6
        self.torso_id, self.floor_id = ref.torso_id, ref.floor_id
        self.floor_ids = f(ref.floor_ids, jnp.int32)
        from mico.terrain import has_geom
        self.rough_floor_id = m.geom('rough_floor').id if has_geom(m, 'rough_floor') else None
        self.home_floor_id = m.geom('home_floor').id if has_geom(m, 'home_floor') else None
        from mico.terrain import rug_items, rug_layout_bank, tile_geoms
        self.tile_ids = f(tile_geoms(m), jnp.int32)  # the tiled floor (kind 3): tiles fixed, rugs from a bank
        if len(self.tile_ids):
            dense = cfg.terrain == "tiled_dense"
            rugs = [(g, friction) for name, _, _, friction, *_ in rug_items(dense)
                    for g in np.flatnonzero(m.geom_bodyid == m.body(f"rug_{name}").id)]
            self.rug_geoms, self.rug_friction = f([g for g, _ in rugs], jnp.int32), f([fr for _, fr in rugs])
            self.rug_pos, self.rug_quat = map(f, rug_layout_bank(m, 4096, dense=dense))
        # The floors that move between episodes are mocap bodies (mico.terrain.FLOOR_BODIES), placed per env at reset.
        # Until 2026-12-14 _model moved them through geom_pos, which MuJoCo Warp never reads again after make_data for
        # a geom fixed to the world (mujoco_warp smooth._geom_local_to_global): every GPU episode stood on the floors
        # as compiled, so rough ground was the flat plane, and the tiles were always in place.
        from mico.terrain import FLOOR_BODIES, floor_heights
        kinds = {"flat": 0, "rough": 1, "home": 2, "tiled": 3}
        self.floor_mocap = [(int(m.body_mocapid[m.body(body).id]), kinds[FLOOR_BODIES[body]])
                            for body in floor_heights(m, "flat")]
        mocap = np.flatnonzero(m.body_mocapid >= 0)[np.argsort(m.body_mocapid[m.body_mocapid >= 0])]
        self.mocap_pos0, self.mocap_quat0 = f(m.body_pos[mocap].reshape(-1, 3)), f(m.body_quat[mocap].reshape(-1, 4))
        self.cap_mocap = ref.cap_mocap  # the rough ground's caps, kept under the robot before every step (_follow_caps)
        self.foot_half = f(m.geom_size[ref.foot_geoms])  # foot collision boxes (sole_clearance)
        self.sole_rest_z = f(ref.sole_rest_z)
        self.gyro_adr = int(ref.gyro_adr)
        self.base_height_target = float(ref.base_height_target)
        self.foot_sites = [int(s) for s in ref.foot_sites]
        self.foot_rest_z = f(ref.foot_rest_z)
        self.foot_bodies = [int(m.site_bodyid[s]) for s in ref.foot_sites]
        self.foot_roots = [int(m.body_rootid[b]) for b in self.foot_bodies]
        self.hand_geoms = [int(g) for g in ref.hand_geoms]
        self.hand_bodies = [int(m.geom_bodyid[g]) for g in self.hand_geoms]
        self.hand_roots = [int(m.body_rootid[b]) for b in self.hand_bodies]
        self.n_limbs = ref.n_limbs
        if cfg.task == "knuckle_walk":  # the stance (MicoWalkEnv.set_config)
            self.fours_act, self.fours_gravity = f(ref.fours_act), f(ref.fours_gravity)
            self.fours_height = ref.fours_height
        if "fours" in ref._init_names:  # the stance as a start state (knuckle_walk; getup, from ref.fours_ref_t)
            self.keyframes["fours"] = f(ref.fours[0])
        self.fours_ref_t = ref.fours_ref_t
        self.noise_idx, self.noise_level = f(ref._noise_idx, jnp.int32), f(ref._noise_level)
        self.obs_scale = f(ref._obs_scale)
        self.reward_keys = list(cfg.rewards)
        if self.bam:
            self.reward_keys.append("current")
        self.reward_weights = {k: float(v) for k, v in cfg.rewards.items()}
        self._nominal = {
            "gain0": f(m.actuator_gainprm[:, 0]),
            "bias1": f(m.actuator_biasprm[:, 1]),
            "damping": f(m.dof_damping),
            "torso_mass": float(m.body_mass[self.torso_id]),
        }

        if impl == "jax":
            # MJX has a fixed list of contact slots (one per candidate pair and contact point); what touching
            # the floor means for each slot is known up front: see MicoWalkEnv._contacts.
            d0 = mjx.forward(self.sys, mjx.make_data(self.sys).replace(qpos=self.init_qpos))  # geom ids set by collision
            g1, g2 = np.asarray(d0._impl.contact.geom1), np.asarray(d0._impl.contact.geom2)
            other = np.where(np.isin(g1, ref.floor_ids), g2, np.where(np.isin(g2, ref.floor_ids), g1, -1))
            self.slots = {k: jnp.asarray(np.flatnonzero(np.isin(other, geoms)), jnp.int32)
                          for k, geoms in contact_groups(ref).items()}

    @property
    def observation_size(self) -> int:
        return self._obs_size

    @property
    def action_size(self) -> int:
        return self._action_size

    @property
    def backend(self) -> str:
        return "mjx"

    # ------------------------------------------------------------------------------------------
    def _model(self, dr: dict) -> mjx.Model:
        """The model with this episode's domain randomisation (MicoWalkEnv._randomize)."""
        s, nom = self.sys, self._nominal
        if self.cfg.terrain != "flat":
            from mico.terrain import SOLREF_HARD, SOLIMP_HARD
            # The floors are placed by reset (floor_mocap); the home field never moves (only 'home' models have it).
            s = s.tree_replace({
                "geom_solref": s.geom_solref.at[self.floor_id].set(jnp.array(SOLREF_HARD)),
                "geom_solimp": s.geom_solimp.at[self.floor_id].set(jnp.array(SOLIMP_HARD)),
            })
        if not self.cfg.randomize:
            return s
        # BAM servos take the gain scale on their firmware gain (step), the others on their position actuator.
        pos = self.posact_ids if self.bam else jnp.arange(s.actuator_gainprm.shape[0])
        friction = s.geom_friction.at[self.floor_ids, 0].set(dr["friction"])
        if len(self.tile_ids):  # each rug keeps its own (mico.terrain.rug_frictions)
            friction = friction.at[self.rug_geoms, 0].set(self.rug_friction)
        return s.tree_replace({
            "geom_friction": friction,
            "body_mass": s.body_mass.at[self.torso_id].set(nom["torso_mass"] * dr["mass_scale"]),
            "actuator_gainprm": s.actuator_gainprm.at[pos, 0].set(nom["gain0"][pos] * dr["kp_scale"][pos]),
            "actuator_biasprm": s.actuator_biasprm.at[pos, 1].set(nom["bias1"][pos] * dr["kp_scale"][pos]),
            "dof_damping": s.dof_damping.at[6:].set(nom["damping"][6:] * dr["damping_scale"]),
        })

    def _sample_dr(self, key) -> dict:
        cfg, m = self.cfg, self.mj_model
        k = jax.random.split(key, 6)
        if cfg.terrain == "mixed":
            terrain = jax.random.randint(k[5], (), 0, 2)
        elif cfg.terrain == "all":
            from mico.terrain import ALL_FLOORS
            ids = jnp.array([{"flat": 0, "rough": 1, "home": 2, "tiled": 3}[n] for n, _ in ALL_FLOORS])
            terrain = jax.random.choice(k[5], ids, p=jnp.array([p for _, p in ALL_FLOORS]))
        else:
            terrain = jnp.array({"flat": 0, "rough": 1, "home": 2, "tiled": 3, "tiled_dense": 3}[cfg.terrain])
        u = lambda k, r, shape=(): jax.random.uniform(k, shape, minval=r[0], maxval=r[1])  # noqa: E731
        if not cfg.randomize:  # BAM still reads these
            return {"terrain": terrain, "kp_scale": jnp.ones(m.nu), "damping_scale": jnp.ones(m.nv - 6),
                    "servo_friction": jnp.ones(self.bam_pos.shape[0])}
        return {
            "terrain": terrain,
            "friction": u(k[0], cfg.friction_range),
            "mass_scale": u(k[1], cfg.torso_mass_scale),
            "kp_scale": u(k[2], cfg.kp_scale, (m.nu,)),
            "damping_scale": u(k[3], cfg.damping_scale, (m.nv - 6,)),
            "servo_friction": u(k[4], cfg.friction_scale, (self.bam_pos.shape[0],)),
        }

    def _sample_command(self, key) -> jax.Array:
        cfg = self.cfg
        k = jax.random.split(key, 4)
        cmd = jnp.stack([
            jax.random.uniform(k[1], minval=cfg.vx_range[0], maxval=cfg.vx_range[1]),
            jax.random.uniform(k[2], minval=cfg.vy_range[0], maxval=cfg.vy_range[1]),
            jax.random.uniform(k[3], minval=cfg.wz_range[0], maxval=cfg.wz_range[1]),
        ])
        return jnp.where(jax.random.uniform(k[0]) < cfg.zero_command_prob, jnp.zeros(3), cmd)

    def _rand_time(self, key, r) -> jax.Array:
        return jax.random.uniform(key, minval=r[0], maxval=r[1])

    def style_reference(self, phase, command) -> jax.Array:
        """MicoWalkEnv.style_reference."""
        st = self.cfg.style
        s1 = jnp.sin(2 * jnp.pi * phase)
        s2 = jnp.sin(4 * jnp.pi * phase)
        speed = jnp.clip(jnp.hypot(command[0], command[1]) / st.full_speed, 0.0, 1.0)
        speed = jnp.maximum(speed, 0.5 * jnp.minimum(1.0, jnp.abs(command[2]) / 0.6))
        swing = st.arm_swing_idle + (st.arm_swing_walk - st.arm_swing_idle) * speed
        ref = self.default_style
        for k, side_sign in ((0, 1.0), (3, -1.0)):
            ref = ref.at[k].add(-swing * s1)
            ref = ref.at[k + 1].add(side_sign * (st.arm_out + st.arm_flap * s2 * speed))
            ref = ref.at[k + 2].add(-side_sign * st.elbow_bounce * 0.5 * (1 + s2) * speed)
        n = len(ARM_JOINTS)
        ref = ref.at[n + 0].add(jnp.clip(st.head_turn * command[2], -0.6, 0.6))
        ref = ref.at[n + 1].add(-st.head_look_up + st.head_nod * s2 * speed)
        ref = ref.at[n + 2].add(st.head_bob * s1 * speed)
        return ref

    # ------------------------------------------------------------------------------------------
    def reset(self, rng: jax.Array, data: mjx.Data | None = None) -> State:
        """A new episode. `data`: an existing state to reuse instead of allocating one (AutoResetWrapper)."""
        cfg = self.cfg
        (rng, k_dr, k_yaw, k_start, k_fallen, k_joint, k_vel, k_angvel, k_phase, k_cmd, k_res, k_push, k_goal,
         k_next_goal, k_noise, k_ref, k_ref_noise) = jax.random.split(rng, 17)
        dr = self._sample_dr(k_dr)
        sys = self._model(dr)

        # Start state (MicoWalkEnv.reset): a keyframe with noise, or a pose from the fallen bank; turned about z.
        banks = {"fallen": self.fallen, "squat": self.squats}
        # "reference": any point of the reference; "roll": a point of its simulated part (MicoWalkEnv.reset)
        refs = ("reference", "roll")
        which = jax.random.choice(k_start, len(self.init_names), p=self.init_probs)
        k_any = jax.random.randint(k_ref, (), 0, self.ref_steps)
        k_roll = jax.random.randint(k_ref, (), 0, self.ref_roll_steps)
        ref_k = jnp.stack([k_roll if name == "roll" else k_any for name in self.init_names])[which]
        ref_start = self.ref_qpos[ref_k].at[0:2].set(0.0)
        ref_start = ref_start.at[self.act_qpos].add(jax.random.uniform(k_ref_noise, (self._action_size,), minval=-0.05, maxval=0.05))
        run_k = jax.random.randint(k_fallen, (), 0, self.run_qpos.shape[0])  # "run": a recorded running state
        candidates = [banks[name][jax.random.randint(k_fallen, (), 0, banks[name].shape[0])] if name in banks
                      else ref_start if name in refs else self.run_qpos[run_k].at[0:2].set(0.0) if name == "run"
                      else self.keyframes[name] for name in self.init_names]
        qpos = jnp.stack(candidates)[which]
        keyframe = jnp.asarray([name not in banks and name not in refs and name != "run" for name in self.init_names])[which]
        from_run = jnp.asarray([name == "run" for name in self.init_names])[which]
        getup_t = {"walk_ready": self.ref_duration, "fours": self.fours_ref_t}  # getup: standing, on all fours
        start_ref_t = jnp.stack([ref_k * self.dt if name in refs else
                                 (getup_t.get(name, 0.0) if cfg.task in ("getup", "recovery") else 0.0)
                                 for name in self.init_names])[which]
        from_ref = jnp.asarray([name in refs for name in self.init_names])[which]
        yaw = jax.random.uniform(k_yaw, minval=-jnp.pi, maxval=jnp.pi)
        qpos = qpos.at[3:7].set(quat_mul(jnp.stack([jnp.cos(yaw / 2), 0.0, 0.0, jnp.sin(yaw / 2)]), qpos[3:7]))
        u = lambda k, n, r: jax.random.uniform(k, (n,), minval=-r, maxval=r) * keyframe  # noqa: E731
        qpos = qpos.at[self.act_qpos].add(u(k_joint, self._action_size, cfg.init_joint_noise))
        qpos = qpos.at[self.act_qpos].set(jnp.clip(qpos[self.act_qpos], self.ctrl_lo, self.ctrl_hi))
        if cfg.terrain_random_starts:
            from mico.terrain import RELIEF, START_RADIUS
            k_angle, k_radius = jax.random.split(jax.random.fold_in(k_dr, 777))
            angle = jax.random.uniform(k_angle, minval=-jnp.pi, maxval=jnp.pi)
            radius = jax.random.uniform(k_radius, minval=START_RADIUS[0], maxval=START_RADIUS[1])
            rough = dr["terrain"] == 1
            xy = radius * jnp.stack([jnp.cos(angle), jnp.sin(angle)])
            qpos = qpos.at[:2].set(jnp.where(rough, xy, qpos[:2]))
            qpos = qpos.at[2].add(jnp.where(rough, RELIEF, 0.))
            if self.home_floor_id is not None:  # anywhere on the home field's start disc (MicoWalkEnv.reset)
                from mico.terrain import HOME_START_LIFT, HOME_START_RADIUS
                home = dr["terrain"] == 2
                k_a, k_r = jax.random.split(jax.random.fold_in(k_dr, 778))
                a = jax.random.uniform(k_a, minval=-jnp.pi, maxval=jnp.pi)
                r = HOME_START_RADIUS * jnp.sqrt(jax.random.uniform(k_r))
                qpos = qpos.at[:2].set(jnp.where(home, r * jnp.stack([jnp.cos(a), jnp.sin(a)]), qpos[:2]))
                qpos = qpos.at[2].add(jnp.where(home, HOME_START_LIFT, 0.))
        if len(self.tile_ids):  # the tiled floor: start where the CPU env does, on the tiles, rugs from the bank
            from mico.terrain import LIPPAGE, TILE_TOP
            qpos = qpos.at[2].add(jnp.where(dr["terrain"] == 3, TILE_TOP + LIPPAGE[1], 0.))
        if data is None:
            data = mjx.make_data(self.mj_model if self.impl == "warp" else sys, **self._data_kwargs)
        if self.floor_mocap:  # every mocap body where the model has it, or the rugs' layout; then the floors
            mocap_pos, mocap_quat = self.mocap_pos0, self.mocap_quat0
            if len(self.tile_ids):
                layout = jax.random.randint(jax.random.fold_in(k_dr, 779), (), 0, self.rug_pos.shape[0])
                tiled = dr["terrain"] == 3
                mocap_pos = self.rug_pos[layout].at[:, 2].add(jnp.where(tiled, 0., -1. - TILE_TOP))
                mocap_quat = self.rug_quat[layout]
            for i, kind in self.floor_mocap:  # mico.terrain.floor_heights
                mocap_pos = mocap_pos.at[i, 2].set(jnp.where(dr["terrain"] == kind, 0., -1.))
            data = data.replace(mocap_pos=mocap_pos, mocap_quat=mocap_quat)
        zeros = jnp.zeros_like
        qvel = zeros(data.qvel).at[0:2].set(u(k_vel, 2, cfg.init_base_velocity))
        qvel = qvel.at[3:6].set(u(k_angvel, 3, cfg.init_base_angvel))
        if cfg.task in RESIDUAL_TASKS:  # reference starts move as the reference does
            rv = self.ref_qvel[ref_k]
            c, s = jnp.cos(yaw), jnp.sin(yaw)
            rv = rv.at[0:2].set(jnp.stack([c * rv[0] - s * rv[1], s * rv[0] + c * rv[1]]))
            qvel = jnp.where(from_ref, rv, qvel)
        if "run" in self.init_names:  # running state's own velocities, turned to the start heading; the stop command
            rv = self.run_qvel[run_k]
            c, s = jnp.cos(yaw), jnp.sin(yaw)
            rv = rv.at[0:2].set(jnp.stack([c * rv[0] - s * rv[1], s * rv[0] + c * rv[1]]))
            qvel = jnp.where(from_run, rv, qvel)
        command = self._sample_command(k_cmd)
        if "run" in self.init_names:
            stop = self.run_stop_commands[jax.random.randint(jax.random.fold_in(k_cmd, 1), (), 0, self.run_stop_commands.shape[0])]
            command = jnp.where(from_run, jnp.stack([stop, 0.0, 0.0]), command)
        qpos,qvel = self.initial_pose(qpos,qvel,command,rng)
        ctrl = self.default_ctrl.at[self.act_ids].set(qpos[self.act_qpos])  # servos start by holding the start pose
        if self.bam:
            ctrl = ctrl.at[self.bam_act].set(0.0)  # torques come with the first physics step
        data = data.replace(qpos=qpos, qvel=qvel, act=zeros(data.act), ctrl=ctrl,
                            qacc_warmstart=zeros(data.qacc_warmstart), time=zeros(data.time))
        data = mjx.forward(sys, self._follow_caps(data))

        phase = self._pushup_phase(start_ref_t) if cfg.task in CYCLIC_TASKS else jax.random.uniform(k_phase)
        goal = jax.random.randint(k_goal, (), 0, 2) if cfg.task == "posture" else jnp.zeros((), jnp.int32)
        info = {
            "rng": rng,
            "dr": dr,
            "step": jnp.zeros((), jnp.int32),
            "phase": phase,
            "command": command,
            "next_resample": self._rand_time(k_res, cfg.resample_seconds),
            "next_push": self._rand_time(k_push, cfg.push_interval),
            "last_action": jnp.zeros(self._action_size),
            "feet_air_time": jnp.zeros(self.n_limbs),
            "last_contact": jnp.ones(self.n_limbs, dtype=bool),
            "style_ref": self.style_reference(phase, command),
            "goal": goal,
            "next_goal": self._rand_time(k_next_goal, cfg.goal_seconds),
            "ref_t": jnp.asarray(start_ref_t, jnp.float32),
            "rotation": jnp.where(from_ref, self.ref_turned[ref_k], 0.0),
            "pitch": self._pitch(data),
        }
        hw_loop = cfg.target_filter or cfg.action_delay[1] > 0
        if hw_loop or "target_jitter" in cfg.rewards:
            info["targets"] = data.qpos[self.act_qpos]
        if "target_jitter" in cfg.rewards:
            info["target_delta"] = jnp.zeros_like(info["targets"])
        if hw_loop:
            delay = jax.random.uniform(jax.random.fold_in(rng, 9731), minval=cfg.action_delay[0], maxval=cfg.action_delay[1])
            info["delay_substeps"] = jnp.minimum(jnp.round(delay / self.mj_model.opt.timestep), self.n_substeps).astype(jnp.int32)
        obs = self._obs(data, info, k_noise)
        metrics = {k: jnp.zeros(()) for k in [*self.reward_keys, "reward"]}  # Brax expects "reward" too
        return State(data, obs, jnp.zeros(()), jnp.zeros(()), metrics, info)

    def initial_pose(self,qpos,qvel,command,rng):
        return qpos,qvel

    def transform_action(self, action, info):
        return action

    def modify_action_base(self, base, info):
        """Optional task-specific servo target prior; ordinary tasks keep their base."""
        return base

    def step(self, state: State, action: jax.Array) -> State:
        cfg = self.cfg
        info = dict(state.info)
        rng, k_cmd, k_res, k_push, k_kick, k_goal, k_noise = jax.random.split(info["rng"], 7)
        sys = self._model(info["dr"])

        action = jnp.clip(self.transform_action(action, info), -1.0, 1.0)
        style_ref = self.style_reference(info["phase"], info["command"])
        if cfg.task in ("walk", "run"):
            base = jnp.concatenate([self.default_leg, style_ref])
        elif cfg.task in RESIDUAL_TASKS:  # reference servo angles at the end of this step
            base = self.ref_act[self._ref_index(info, ahead=1)]
        elif cfg.task == "knuckle_walk":
            base = self.fours_act
        else:  # posture: around the goal keyframe the policy was shown (MicoWalkEnv._action_base)
            base = self.goal_act[info["goal"]] if cfg.task == "posture" else self.default_act
        base = self.modify_action_base(base, info)
        targets = jnp.clip(base + action * self.action_scales, self.ctrl_lo, self.ctrl_hi)
        hw_loop = "delay_substeps" in info
        if "targets" in info:
            held = info["targets"]
            if cfg.target_filter:
                targets = jnp.clip(runtime_limit_targets(jnp, held, targets, info["command"], self.dt, cfg.task == "walk"),
                                   self.ctrl_lo, self.ctrl_hi)
            info["targets"] = targets
        pipeline_state = self._follow_caps(state.pipeline_state)
        if self.bam:
            data = pipeline_state.replace(ctrl=pipeline_state.ctrl.at[self.posact_ids].set(targets[self.posact_pos]))
            dr = info["dr"]
            kp = cfg.servo_kp * dr["kp_scale"][self.bam_gain_idx]
            damping_scale = dr["damping_scale"][self.bam_damping_idx]

            data, peak_a = self._integrate_bam(sys, data, targets, kp, dr["servo_friction"], damping_scale,
                                               held if hw_loop else None, info.get("delay_substeps"))
        else:
            data = pipeline_state.replace(ctrl=self.default_ctrl.at[self.act_ids].set(targets))
            data = jax.lax.fori_loop(0, self.n_substeps, lambda _, d: mjx.step(sys, d), data)

        step = info["step"] + 1
        t = step * self.dt
        phase = (self._pushup_phase(info["ref_t"] + self.dt) if cfg.task in CYCLIC_TASKS else
                 (info["phase"] + self.dt / cfg.gait_period) % 1.0)
        resample = t >= info["next_resample"]
        command = jnp.where(resample, self._sample_command(k_cmd), info["command"])
        next_resample = jnp.where(resample, t + self._rand_time(k_res, cfg.resample_seconds), info["next_resample"])
        next_push = info["next_push"]
        if cfg.randomize and cfg.push_velocity > 0:
            push = t >= next_push
            kick = jax.random.uniform(k_kick, (2,), minval=-cfg.push_velocity, maxval=cfg.push_velocity)
            data = data.replace(qvel=data.qvel.at[0:2].add(jnp.where(push, kick, 0.0)))
            next_push = jnp.where(push, t + self._rand_time(k_push, cfg.push_interval), next_push)

        goal, next_goal = info["goal"], info["next_goal"]
        ref_t = info["ref_t"] + self.dt
        if cfg.task == "posture":
            switch = t >= next_goal
            goal = jnp.where(switch, 1 - goal, goal)
            next_goal = jnp.where(switch, t + self._rand_time(k_goal, cfg.goal_seconds), next_goal)

        contact, fatal, undesired, head = self._contacts(data, hands=cfg.task in ("knuckle_walk", "pushup"))
        info.update(rng=rng, step=step, phase=phase, command=command, next_resample=next_resample,
                    next_push=next_push, style_ref=style_ref, goal=goal, next_goal=next_goal, ref_t=ref_t)
        R = data.xmat[self.torso_id]
        if cfg.task == "pushup":
            terms, strayed = self._pushup_terms(data, info, action, contact, undesired)
            terminated = fatal | (data.qpos[2] < cfg.min_base_height) | (strayed & (ref_t > cfg.track_grace))
        elif cfg.task in ROLL_TASKS:
            terms, info, terminated = self._somersault_terms(data, info, action)
        elif cfg.task in MOTION_TASKS:
            terms, strayed = self._motion_terms(data, info, action, contact)
            terminated = head | (strayed & (ref_t > cfg.track_grace))
        elif cfg.task in ("walk", "run"):
            terms, info = self._walk_terms(data, info, action, contact, undesired)
            terminated = fatal | (data.qpos[2] < cfg.min_base_height) | (R[2, 2] < cfg.max_tilt_cos)
        elif cfg.task == "knuckle_walk":
            terms, info = self._knuckle_terms(data, info, action, contact, undesired)
            terminated = fatal | (data.qpos[2] < cfg.min_base_height)
        elif cfg.task == "getup":
            terms, strayed = self._getup_terms(data, info, action)
            terminated = strayed & (ref_t > cfg.track_grace)
        else:
            terms = self._posture_terms(data, info, action)
            terminated = head | (R[2, 2] < cfg.posture_tilt_cos)
        if "target_jitter" in self.reward_weights:
            delta = targets - held
            cost = target_jitter(jnp, delta, info["target_delta"], self.dt)
            terms["target_jitter"] = jnp.where(step >= 3, cost, 0.)
            info["target_delta"] = delta
        if "termination" in self.reward_weights:
            terms["termination"] = terminated.astype(jnp.float32)
        weighted = {k: self.reward_weights[k] * v for k, v in terms.items()}
        if self.bam:
            weighted["current"] = current_reward(jnp, peak_a)
        reward = sum(weighted.values())
        weighted["reward"] = reward

        info["last_action"] = action
        obs = self._obs(data, info, k_noise)
        return state.replace(pipeline_state=data, obs=obs, reward=reward, done=terminated.astype(jnp.float32),
                             metrics=weighted, info=info)

    def _integrate_bam(self, sys, data, targets, kp, friction_scale, damping_scale, held, delay):
        """Include the old command during transmission and use pre-integration joint speeds."""
        def integrate(i, carry):
            d, peak = carry
            command = jnp.where(i < delay, held, targets) if held is not None else targets
            after = self._bam_step(sys, d, command, kp, friction_scale, damping_scale)
            amps = supply_current(jnp, after.ctrl[self.bam_act], d.qvel[self.bam_dof], self.cfg.supply_voltage)
            return after, jnp.maximum(peak, amps)

        return jax.lax.fori_loop(0, self.n_substeps, integrate, (data, jnp.zeros((), data.qvel.dtype)))

    def _follow_caps(self, data: mjx.Data) -> mjx.Data:
        """MicoWalkEnv._follow_caps: the rough ground's body to the whole period nearest the torso (once per control
        step here, before each physics step on the CPU: the field looks the same either way)."""
        if self.cap_mocap is None:
            return data
        from mico.terrain import cap_origin
        return data.replace(mocap_pos=data.mocap_pos.at[self.cap_mocap, :2].set(cap_origin(data.qpos[:2], jnp)))

    def _bam_step(self, sys: mjx.Model, data: mjx.Data, targets, kp, friction_scale, damping_scale) -> mjx.Data:
        """MicoWalkEnv._physics_step: BAM servo torques and frictions, then one MuJoCo step."""
        dq = data.qvel[self.bam_dof]
        torque = motor_torque(jnp, targets[self.bam_pos], data.qpos[self.bam_qpos], dq, kp, self.cfg.supply_voltage,
                              kd=self.cfg.servo_kd)
        external = -data.qfrc_bias[self.bam_dof] + data.qfrc_constraint[self.bam_dof] - self._joint_friction_force(data)
        frictionloss, damping = friction(jnp, data.qfrc_actuator[self.bam_dof], external, dq)
        sys = sys.tree_replace({
            "dof_frictionloss": sys.dof_frictionloss.at[self.bam_dof].set(frictionloss * friction_scale),
            "dof_damping": sys.dof_damping.at[self.bam_dof].set(damping * damping_scale),
        })
        return mjx.step(sys, data.replace(ctrl=data.ctrl.at[self.bam_act].set(torque)))

    def _joint_friction_force(self, data: mjx.Data) -> jax.Array:
        """MicoWalkEnv._joint_friction_force (Warp's constraint rows: type, id, force; nefc of them in use)."""
        impl = data._impl
        rows = jnp.arange(impl.efc__type.shape[-1])
        valid = (rows < impl.nefc) & (impl.efc__type == int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF))
        nv = data.qvel.shape[-1]
        force = jnp.zeros(nv + 1).at[jnp.where(valid, impl.efc__id, nv)].add(jnp.where(valid, impl.efc__force, 0.0))
        return force[self.bam_dof]

    # ------------------------------------------------------------------------------------------
    def _obs(self, data: mjx.Data, info: dict, key) -> jax.Array:
        R = data.xmat[self.torso_id]
        phase = info["phase"]
        o = jnp.concatenate([
            data.sensordata[self.gyro_adr : self.gyro_adr + 3],
            -R[2],  # gravity in the body frame
            info["command"] * jnp.array([4.0, 4.0, 1.0]),
            data.qpos[self.act_qpos] - self.default_act,
            data.qvel[self.act_qvel],
            info["last_action"],
            jnp.stack([jnp.sin(2 * jnp.pi * phase), jnp.cos(2 * jnp.pi * phase)]),
            # posture goal, or for getup and somersault the progress through the reference
            (self._pushup_phase(info["ref_t"]) if self.cfg.task in CYCLIC_TASKS else
             jnp.minimum(info["ref_t"] / self.ref_duration, 1.0) if self.cfg.task in REFERENCE_TASKS
             else info["goal"].astype(jnp.float32))[None],
        ]) * self.obs_scale
        level = self.noise_level * self.cfg.obs_noise
        noise = jax.random.uniform(key, level.shape, minval=-1.0, maxval=1.0) * level
        return o.at[self.noise_idx].add(noise)

    def _contacts(self, data: mjx.Data, hands: bool = False):
        """MicoWalkEnv._contacts. JAX: a contact slot is a contact when its distance is negative. Warp: the
        contact sensors count each geom's contacts with the floor."""
        if self.impl == "warp":
            count = {k: jnp.sum(data.sensordata[jnp.asarray(a)]) for k, a in self.contact_adr.items()}
        else:
            active = data._impl.contact.dist < 0
            count = {k: jnp.sum(active[idx]) for k, idx in self.slots.items()}
        if hands:
            limbs = jnp.stack([count[k] > 0 for k in ("left", "right", "left_hand", "right_hand")])
            return limbs, count["fatal"] > 0, count["undesired"], count["head"] > 0
        foot = jnp.stack([count["left"] > 0, count["right"] > 0])
        return foot, count["fatal"] > 0, count["undesired"] + count["left_hand"] + count["right_hand"], count["head"] > 0

    def _point_velocity(self, data: mjx.Data, body: int, root: int, pos: jax.Array) -> jax.Array:
        """Linear velocity in the world frame of a point `pos` fixed to `body` (mj_objectVelocity, flg_local=0)."""
        cvel = data.cvel[body]  # (angular, linear) at the subtree centre of mass
        offset = pos - data.subtree_com[root]
        return cvel[3:] - jnp.cross(offset, cvel[:3])

    def _site_velocity(self, data: mjx.Data, i: int) -> jax.Array:
        """Linear velocity of foot site i in the world frame (mj_objectVelocity, flg_local=0)."""
        return self._point_velocity(data, self.foot_bodies[i], self.foot_roots[i], data.site_xpos[self.foot_sites[i]])

    def _hand_velocity(self, data: mjx.Data, i: int) -> jax.Array:
        """Linear velocity of hand i's collision box centre in the world frame (mj_objectVelocity, flg_local=0)."""
        return self._point_velocity(data, self.hand_bodies[i], self.hand_roots[i], data.geom_xpos[self.hand_geoms[i]])

    def _walk_terms(self, data: mjx.Data, info: dict, action, contact, undesired):
        """MicoWalkEnv._walk_terms."""
        cfg = self.cfg
        R = data.xmat[self.torso_id]
        yaw = jnp.arctan2(-R[1, 1], -R[0, 1])
        c, s = jnp.cos(yaw), jnp.sin(yaw)
        vx, vy, vz = data.qvel[0], data.qvel[1], data.qvel[2]
        fwd, left = c * vx + s * vy, -s * vx + c * vy
        w = R @ data.qvel[3:6]
        gx, gy = -R[2, 0], -R[2, 1]
        cmd, phase = info["command"], info["phase"]
        moving = (jnp.hypot(cmd[0], cmd[1]) > 0.03) | (jnp.abs(cmd[2]) > 0.1)
        stance = jnp.stack([phase < 0.5, phase >= 0.5])
        if cfg.task == "run":
            stance = jnp.where(cmd[0] > 0.3, jnp.stack([phase < 0.4, (phase >= 0.5) & (phase < 0.9)]), stance)
        expected = jnp.where(moving, stance, jnp.ones(2, dtype=bool))

        first_contact = contact & ~info["last_contact"]
        air_time = info["feet_air_time"] + self.dt
        air_reward = jnp.where(moving, jnp.sum((air_time - cfg.target_air_time) * first_contact), 0.0)
        info["feet_air_time"] = jnp.where(contact, 0.0, air_time)
        info["last_contact"] = contact

        slip = sum(jnp.where(contact[i], jnp.sum(self._site_velocity(data, i)[:2] ** 2), 0.0) for i in range(2))
        q_err = data.qpos[self.leg_qpos] - self.default_leg
        torques = data.actuator_force[self.act_ids] / self.force_max
        style_err = data.qpos[self.style_qpos] - info["style_ref"]
        style_action = action[len(LEG_JOINTS) :]
        sq = lambda x: jnp.sum(x**2)  # noqa: E731
        terms = {
            "tracking_lin_vel": jnp.exp(-((cmd[0] - fwd) ** 2 + (cmd[1] - left) ** 2) / cfg.tracking_sigma_lin),
            "tracking_ang_vel": jnp.exp(-((cmd[2] - w[2]) ** 2) / cfg.tracking_sigma_ang),
            "lin_vel_z": vz**2,
            "ang_vel_xy": w[0] ** 2 + w[1] ** 2,
            "orientation": gx**2 + gy**2,
            "base_height": (data.qpos[2] - self.base_height_target) ** 2,
            "torques": sq(torques),
            "action_rate": sq(action - info["last_action"]),
            "joint_vel": sq(data.qvel[self.leg_qvel]),
            "feet_air_time": air_reward,
            "contact_phase": jnp.sum(contact == expected) / 2.0,
            "feet_slip": slip,
            "hip_roll": sq(q_err[self.hip_roll_idx]),
            "stand_still": jnp.where(moving, 0.0, jnp.sum(jnp.abs(q_err))),
            "undesired_contacts": undesired.astype(jnp.float32),
            "style": jnp.exp(-sq(style_err) / cfg.style.tracking_sigma),
            "style_residual": sq(style_action),
            "alive": jnp.ones(()),
        }
        if cfg.task == "run":
            terms["flight"] = (~expected.any() & ~contact.any()).astype(jnp.float32) * jnp.clip(fwd / 0.3, 0., 1.)
        # Keep these training-only terms identical to MicoWalkEnv._walk_terms.
        if "rearward_com" in cfg.rewards:
            masses = self.robot_body_mass * jnp.where(self.robot_body_ids == self.torso_id,
                                                       info["dr"]["mass_scale"], 1.)
            com = jnp.sum(data.xipos[self.robot_body_ids] * masses[:, None], axis=0) / masses.sum()
            delta = com - data.geom_xpos[self.foot_geoms].mean(axis=0)
            rear = jnp.maximum(-(c * delta[0] + s * delta[1]) - 0.005, 0.) / 0.025
            terms["rearward_com"] = jnp.where(cmd[0] > 0.03, jnp.minimum(rear**2, 4.), 0.)
        if "backward_lean" in cfg.rewards:
            terms["backward_lean"] = jnp.where(cmd[0] > 0.03, jnp.maximum(gy, 0.)**2, 0.)
        if "foot_clearance" in cfg.rewards or "sole_clearance" in cfg.rewards:
            # A swinging foot follows a half sine up to cfg.foot_clearance over its half of the gait clock; what
            # it is short of that, squared (MicoWalkEnv._walk_terms). foot_clearance: the foot site's height;
            # sole_clearance: the lowest corner of the foot's collision box.
            swing = jnp.clip(jnp.stack([phase - 0.5, phase]) * 2.0, 0.0, 1.0)
            want = cfg.foot_clearance * jnp.sin(jnp.pi * swing)
            def short(height):
                return jnp.where(moving, jnp.sum((jnp.maximum(want - height, 0.) / cfg.foot_clearance) ** 2 * ~expected), 0.)
            if "foot_clearance" in cfg.rewards:
                site = jnp.stack([data.site_xpos[i, 2] for i in self.foot_sites])
                terms["foot_clearance"] = short(site - self.foot_rest_z)
            if "sole_clearance" in cfg.rewards:
                corners = jnp.array([[x, y, z] for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)])
                R = data.geom_xmat[self.foot_geoms]                                    # (2, 3, 3)
                local = corners[None] * self.foot_half[:, None]                       # (2, 8, 3)
                z = data.geom_xpos[self.foot_geoms, 2][:, None] + jnp.einsum("fcj,fj->fc", local, R[:, 2, :])
                terms["sole_clearance"] = short(z.min(axis=1) - self.sole_rest_z)
        return terms, info

    def _knuckle_terms(self, data: mjx.Data, info: dict, action, contact, undesired):
        """MicoWalkEnv._knuckle_terms."""
        cfg = self.cfg
        R = data.xmat[self.torso_id]
        yaw = jnp.arctan2(-R[1, 1], -R[0, 1])
        c, s = jnp.cos(yaw), jnp.sin(yaw)
        vx, vy, vz = data.qvel[0], data.qvel[1], data.qvel[2]
        fwd, left = c * vx + s * vy, -s * vx + c * vy
        w = R @ data.qvel[3:6]
        cmd, phase = info["command"], info["phase"]
        moving = (jnp.hypot(cmd[0], cmd[1]) > 0.03) | (jnp.abs(cmd[2]) > 0.1)
        first = phase < 0.5
        expected = jnp.where(moving, jnp.stack([first, ~first, ~first, first]), jnp.ones(4, dtype=bool))

        first_contact = contact & ~info["last_contact"]
        air_time = info["feet_air_time"] + self.dt
        air_reward = jnp.where(moving, jnp.sum((air_time - cfg.target_air_time) * first_contact), 0.0)
        info["feet_air_time"] = jnp.where(contact, 0.0, air_time)
        info["last_contact"] = contact

        velocities = [self._site_velocity(data, i) for i in range(2)] + [self._hand_velocity(data, i) for i in range(2)]
        slip = sum(jnp.where(contact[i], jnp.sum(v[:2] ** 2), 0.0) for i, v in enumerate(velocities))
        gravity_err = -R[2] - self.fours_gravity
        q_err = data.qpos[self.act_qpos] - self.fours_act
        terms = {
            "tracking_lin_vel": jnp.exp(-((cmd[0] - fwd) ** 2 + (cmd[1] - left) ** 2) / cfg.tracking_sigma_lin),
            "tracking_ang_vel": jnp.exp(-((cmd[2] - w[2]) ** 2) / cfg.tracking_sigma_ang),
            "lin_vel_z": vz**2,
            "ang_vel_xy": w[0] ** 2 + w[1] ** 2,
            "orientation": jnp.sum(gravity_err**2),
            "base_height": (data.qpos[2] - self.fours_height) ** 2,
            **self._smoothness_terms(data, info, action),
            "feet_air_time": air_reward,
            "contact_phase": jnp.sum(contact == expected) / 4.0,
            "feet_slip": slip,
            "stand_still": jnp.where(moving, 0.0, jnp.sum(jnp.abs(q_err))),
            "undesired_contacts": undesired.astype(jnp.float32),
            "alive": jnp.ones(()),
        }
        return terms, info

    def _smoothness_terms(self, data: mjx.Data, info: dict, action) -> dict:
        torques = data.actuator_force[self.act_ids] / self.force_max
        sq = lambda x: jnp.sum(x**2)  # noqa: E731
        return {"torques": sq(torques), "action_rate": sq(action - info["last_action"]),
                "joint_vel": sq(data.qvel[self.act_qvel])}

    def _ref_index(self, info: dict, ahead: int = 0):
        k = jnp.round(info["ref_t"] / self.dt).astype(jnp.int32) + ahead
        if self.cfg.task in CYCLIC_TASKS:
            return jnp.where(k < self.ref_intro_steps, k, self.ref_intro_steps +
                             (k - self.ref_intro_steps) % (self.ref_steps - self.ref_intro_steps - 1))
        return jnp.minimum(k, self.ref_steps - 1)

    def _pushup_phase(self, t):
        intro = self.ref_intro_steps * self.dt
        return jnp.where(t < intro, t / max(intro, self.dt) - 1.,
                         ((t - intro) / self.ref_cycle_duration) % 1.)

    def _pushup_terms(self, data, info, action, contact, undesired):
        terms, strayed = self._getup_terms(data, info, action)
        velocities = [self._site_velocity(data, i) for i in range(2)] + [self._hand_velocity(data, i) for i in range(2)]
        slip = sum(jnp.where(contact[i], jnp.sum(v[:2] ** 2), 0.0) for i, v in enumerate(velocities))
        terms.update(support=jnp.mean(contact.astype(jnp.float32)), feet_slip=slip,
                     horizontal_motion=jnp.sum(data.qvel[:2] ** 2) + data.qvel[5] ** 2,
                     undesired_contacts=undesired.astype(jnp.float32))
        up = data.geom_xmat[jnp.array(self.hand_geoms), 2, 2]
        tilt = jnp.arccos(jnp.clip(up, -1., 1.))
        bends = data.qpos[self.pushup_leg_qpos]
        active = info["ref_t"] >= self.ref_intro_steps * self.dt
        terms.update(flat_hands=jnp.where(active, jnp.exp(-jnp.sum(tilt**2) / .01), 0.),
                     straight_legs=jnp.where(active, jnp.exp(-jnp.sum(bends**2) / .02), 0.))
        return terms, strayed

    def _motion_terms(self, data, info, action, contact):
        terms, strayed = self._getup_terms(data, info, action)
        ids = jnp.concatenate([self.foot_geoms, jnp.array(self.hand_geoms)])
        limbs = (data.geom_xpos[ids] - data.qpos[:3]) @ data.xmat[self.torso_id]
        error = limbs - self.ref_limbs[self._ref_index(info)]
        slip = sum(jnp.where(contact[i], jnp.sum(self._site_velocity(data, i)[:2]**2), 0.0) for i in range(2))
        terms.update(track_limbs=jnp.exp(-jnp.sum(error**2) / 0.003), feet_slip=slip,
                     horizontal_motion=jnp.sum(data.qvel[:2]**2) + data.qvel[5]**2)
        return terms, strayed

    def _getup_terms(self, data: mjx.Data, info: dict, action):
        """MicoWalkEnv._getup_terms."""
        cfg = self.cfg
        k = self._ref_index(info)
        pose_err = data.qpos[self.act_qpos] - self.ref_act[k]
        height_err = data.qpos[2] - self.ref_height[k]
        gravity_err = -data.xmat[self.torso_id][2] - self.ref_gravity[k]
        g2 = jnp.sum(gravity_err**2)
        terms = {
            "track_pose": jnp.exp(-jnp.sum(pose_err**2) / cfg.track_pose_sigma),
            "track_height": jnp.exp(-(height_err**2) / cfg.track_height_sigma),
            "track_orientation": jnp.exp(-g2 / cfg.track_gravity_sigma),
            **self._smoothness_terms(data, info, action),
        }
        return terms, (jnp.abs(height_err) > cfg.track_max_height_error) | (g2 > cfg.track_max_gravity_error)

    def _posture_terms(self, data: mjx.Data, info: dict, action) -> dict:
        """MicoWalkEnv._posture_terms."""
        cfg, g = self.cfg, info["goal"]
        pose_err = data.qpos[self.act_qpos] - self.goal_act[g]
        gravity_err = -data.xmat[self.torso_id][2] - self.goal_gravity[g]
        return {
            "goal_pose": jnp.exp(-jnp.sum(pose_err**2) / cfg.pose_sigma),
            "goal_height": jnp.exp(-((data.qpos[2] - self.goal_height[g]) ** 2) / cfg.height_sigma),
            "goal_orientation": jnp.exp(-jnp.sum(gravity_err**2) / cfg.gravity_sigma),
            "lin_vel_z": data.qvel[2] ** 2,
            **self._smoothness_terms(data, info, action),
        }

    def _pitch(self, data: mjx.Data) -> jax.Array:
        """MicoWalkEnv._pitch."""
        R = data.xmat[self.torso_id]
        return jnp.arctan2(R[2, 1], R[2, 2])

    def _somersault_terms(self, data: mjx.Data, info: dict, action):
        """MicoWalkEnv._somersault_terms."""
        cfg, R = self.cfg, data.xmat[self.torso_id]
        terms, strayed = self._getup_terms(data, info, action)
        pitch = self._pitch(data)
        delta = (pitch - info["pitch"] + jnp.pi) % (2 * jnp.pi) - jnp.pi
        before = cfg.rotation_direction * info["rotation"] < cfg.somersault_turn
        rotation = info["rotation"] + delta
        info["pitch"], info["rotation"] = pitch, rotation
        terms.update({
            "rotation": jnp.where(before, cfg.rotation_direction * delta, 0.0),
            "completed": (before & (cfg.rotation_direction * rotation >= cfg.somersault_turn)).astype(jnp.float32),
            "side_tilt": R[2, 0] ** 2,
            "yaw_rate": data.qvel[5] ** 2,
        })
        k = jnp.minimum(jnp.round(info["ref_t"] / self.dt).astype(jnp.int32), self.ref_steps - 1)
        up = data.geom_xmat[self.foot_geoms][:, :, 2]  # soles' up axes
        contact = self._contacts(data)[0]
        terms["track_feet"] = jnp.exp(-jnp.sum((up - self.ref_feet_up[k]) ** 2) / cfg.track_feet_sigma)
        terms["feet_flat"] = jnp.sum(contact * (2 * up[:, 2] - 1))
        return terms, info, strayed

# ---------------------------------------------------------------------------------------------- training wrappers
class AutoResetWrapper(Wrapper):
    """Resets finished envs to a fresh random start.

    Brax's own AutoResetWrapper restarts every env from the state of its first reset, which would replay
    the same yaw, leg offsets, phase, command and domain randomisation each episode."""

    def reset(self, rng: jax.Array) -> State:
        state = self.env.reset(rng)
        state.info["time_out"] = jnp.zeros(rng.shape[:-1])
        return state

    def step(self, state: State, action: jax.Array) -> State:
        state.info.update(steps=jnp.where(state.done, 0, state.info["steps"]))
        state = self.env.step(state.replace(done=jnp.zeros_like(state.done)), action)
        keys = jax.vmap(jax.random.split)(state.info["rng"])
        fresh = jax.vmap(self.unwrapped.reset)(keys[:, 1], state.pipeline_state)
        done = state.done

        def pick(new, old):
            if old.ndim == 0 or old.shape[0] != done.shape[0]:
                return old  # shared by all envs (Warp's contact list): rebuilt by the next step
            return jnp.where(done.reshape(done.shape + (1,) * (old.ndim - done.ndim)), new, old)

        info = dict(state.info)
        info["rng"] = keys[:, 0]
        info["time_out"] = info["truncation"]  # PPO's bootstrap_on_timeout
        for k in ENV_INFO:
            info[k] = jax.tree.map(pick, fresh.info[k], info[k])
        # A fresh episode must not inherit the previous robot's final command, velocity or delay.
        for k in ("targets", "target_delta", "delay_substeps"):
            if k in fresh.info:
                info[k] = pick(fresh.info[k], info[k])
        return state.replace(pipeline_state=jax.tree.map(pick, fresh.pipeline_state, state.pipeline_state),
                             obs=pick(fresh.obs, state.obs), info=info)


def wrap_for_training(env: Env, episode_length: int = 1000, action_repeat: int = 1, randomization_fn=None) -> Env:
    """brax.envs.training.wrap, with the real auto-reset above (domain randomisation is done by the env)."""
    assert randomization_fn is None, "MicoWalkMjx randomises itself at every reset"
    return AutoResetWrapper(EpisodeWrapper(VmapWrapper(env), episode_length, action_repeat))
