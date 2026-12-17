"""Harambot v1.1 skating world: passive wheels, unchanged nineteen BAM servos.

Rigid contacts, solid-print masses and sleeve-bearing resistance are simulation
assumptions. Ordinary walking/skill scenes are never changed by this module.
"""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from mico.env import SCENE_XML, MicoWalkEnv, TaskConfig, heading_yaw, ACT_JOINTS, JITTER_WEIGHT
from mico.rollerblade_spec import (
    AXLE_Z, DECK_CENTER_Y, DECK_HALF_LENGTH, DECK_HALF_WIDTH, DECK_T, DISPLAY_X,
    SOLE_LIFT, WHEEL_RADIUS, WHEEL_WIDTH, WHEEL_Y,
)

CAD = Path(__file__).resolve().parents[1] / 'cad/rollerblades'
ASSEMBLY_XML = SCENE_XML.with_name('assembly_scene.xml')
SKATING_XML = SCENE_XML.with_name('rollerblade_scene.xml')


def _inertial(body, parts, origin):
    mass = sum(p['mass'] for p in parts)
    com = sum(p['mass']*np.asarray(p['com']) for p in parts)/mass
    inertia = np.zeros((3,3))
    for p in parts:
        r = np.asarray(p['com'])-com
        inertia += np.asarray(p['inertia']) + p['mass']*(np.eye(3)*(r@r)-np.outer(r,r))
    body.mass, body.ipos = mass, com-origin
    eig, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes)<0:
        axes[:,0]*=-1
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, axes.ravel())
    body.inertia, body.iquat = eig, quat
    body.explicitinertial = True


def _visuals(spec, body, parts, origin, prefix):
    for i,p in enumerate(parts):
        name = f'{prefix}_{i}'
        mesh = spec.add_mesh(name=name, file=str(CAD/p['file']))
        geom = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH,
                            pos=-origin, rgba=[*p['color'],1], contype=0, conaffinity=0,
                            group=2, mass=0)
        geom.meshname = mesh.name


def write_worlds():
    """Build only accessory worlds. Re-run after export_parts or rebuilding mico.xml."""
    parts = json.loads((CAD/'parts.json').read_text())
    frame_collisions = json.loads((CAD/'collisions.json').read_text())
    # Assembly display: two independent world children, no constraints to the bot.
    spec = mujoco.MjSpec.from_file(str(SCENE_XML))
    for side, x in zip(('left', 'right'), DISPLAY_X):
        body = spec.worldbody.add_body(name=f'{side}_rollerblade_display',
                                      pos=[x*.001, 0, SOLE_LIFT*.001])
        _visuals(spec,body,parts,np.zeros(3),f'{side}_display')
        _inertial(body,parts,np.zeros(3))
    _save_portable(spec, ASSEMBLY_XML)

    spec = mujoco.MjSpec.from_file(str(SCENE_XML))
    original = spec.compile()
    feet={side:spec.body(f'{side}_foot') for side in ('left','right')}
    for side in ('left', 'right'):
        foot=feet[side]
        collision=original.geom(f'{side}_foot_collision')
        offset = [collision.pos[0], 0, original.site(f'{side}_foot').pos[2]]
        chassis = foot.add_body(name=f'{side}_skate', pos=offset)
        fixed=[p for p in parts if p['moving'] is None]
        _visuals(spec,chassis,fixed,np.zeros(3),f'{side}_chassis')
        _inertial(chassis,fixed,np.zeros(3))
        chassis.add_geom(name=f'{side}_skate_frame_collision',type=mujoco.mjtGeom.mjGEOM_BOX,
                         pos=[0, DECK_CENTER_Y*.001, -DECK_T*.0005],
                         size=[DECK_HALF_WIDTH*.001, DECK_HALF_LENGTH*.001, DECK_T*.0005], mass=0,
                         contype=2,conaffinity=1,group=3,rgba=[.2,.3,.8,.2])
        for i, p in enumerate(frame_collisions):
            # The fairing names are stable identifiers for both rail contacts.
            mesh = spec.add_mesh(name=f'{side}_skate_fairing_{i}', file=str(CAD/p['file']))
            geom = chassis.add_geom(name=f'{side}_skate_fairing_collision_{i}',
                                    type=mujoco.mjtGeom.mjGEOM_MESH, mass=0,
                                    contype=2, conaffinity=1, group=3, rgba=[1,.8,.1,.2])
            geom.meshname = mesh.name
        for i, y in enumerate(WHEEL_Y):
            origin = np.array([0, y*.001, AXLE_Z*.001])
            wheel=chassis.add_body(name=f'{side}_wheel_{i}',pos=origin)
            wheel.add_joint(name=f'{side}_wheel_{i}',type=mujoco.mjtJoint.mjJNT_HINGE,
                            axis=[1,0,0],limited=False,damping=.000002,frictionloss=.00001,armature=0)
            moving=[p for p in parts if p['moving']==i]
            _visuals(spec,wheel,moving,origin,f'{side}_wheel_{i}_visual')
            _inertial(wheel,moving,origin)
            # Ellipsoids have analytic smooth contact on CPU and Warp; rotating about
            # the short axis gives the same circular tread section as the CAD cylinder.
            wheel.add_geom(name=f'{side}_wheel_{i}_collision',type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                           size=[WHEEL_WIDTH*.0005,WHEEL_RADIUS*.001,WHEEL_RADIUS*.001],mass=0,
                           contype=2,conaffinity=1,condim=3,friction=[.85,.001,.00001],
                           priority=1,group=3,rgba=[1,.5,.1,.2])
    # Inserted child joints change the robot's qpos addresses. Rebuild keys by
    # joint name, including every original scalar coordinate, with wheels at zero.
    expanded=spec.compile()
    for key in spec.keys:
        old=original.key(key.name).qpos
        q=np.zeros(expanded.nq)
        q[:7]=old[:7]
        q[2]+=SOLE_LIFT*.001+.0005
        for j in range(1,original.njnt):
            q[expanded.joint(original.joint(j).name).qposadr[0]]=old[original.jnt_qposadr[j]]
        key.qpos=q
    _save_portable(spec, SKATING_XML)


def _save_portable(spec,path):
    # Serialized MjSpec retains absolute mesh paths. Store paths relative to assets
    # so a frozen training directory can be copied to another machine unchanged.
    root=ET.fromstring(spec.to_xml())
    # Preserve original robot precision: MjSpec serializes at only six digits.
    import copy
    robot=ET.parse(SCENE_XML.with_name('mico.xml')).getroot()
    by_name={b.get('name'):b for b in root.findall('.//body')}
    for old in robot.findall('.//body'):
        target=by_name[old.get('name')]
        target.attrib.clear();target.attrib.update(old.attrib)
        for tag in ('inertial','joint','freejoint','geom','site','camera','light'):
            for child in list(target.findall(tag)):
                target.remove(child)
            for child in old.findall(tag):
                target.append(copy.deepcopy(child))
    for tag in ('default','option','equality','actuator','sensor','contact'):
        old=robot.find(tag)
        if old is not None:
            for child in list(root.findall(tag)):
                root.remove(child)
            root.append(copy.deepcopy(old))
    import os
    for mesh in root.findall('./asset/mesh'):
        if 'file' in mesh.attrib:
            file=Path(mesh.attrib['file'])
            if not file.is_absolute():
                # Imported robot meshes are relative to the original scene folder.
                file=SCENE_XML.parent/file
            mesh.set('file',os.path.relpath(file,path.parent))
    ET.indent(root)
    from mico.onshape_import import write_if_changed
    write_if_changed(path,ET.tostring(root,encoding='unicode').encode())
    mujoco.MjModel.from_xml_path(str(path))


def skating_config(**overrides):
    cfg=TaskConfig(task='walk',terrain='flat',episode_seconds=20.,gait_period=2.0,
                   action_scale=.25,init_joint_noise=.03,init_base_velocity=.015,
                   init_base_angvel=.03,vx_range=(.08,.2),vy_range=(0.,0.),wz_range=(-.4,.4),
                   zero_command_prob=.15,push_velocity=.03,tracking_sigma_lin=.025,tracking_sigma_ang=.01,
                   min_base_height=.12,max_tilt_cos=.7)
    cfg.rewards=dict(tracking_lin_vel=5.0,tracking_ang_vel=5.,forward_progress=4.,idle_motion=-10.,stride_pose=.3,alive=.5,
                     orientation=-3.,base_height=-400.,lin_vel_z=-1.,ang_vel_xy=-.03,
                     action_rate=-.025,target_jitter=JITTER_WEIGHT,torques=-.0001,joint_vel=-.0002,
                     lateral_slip=-8.,rolling_slip=-2.,support=2.,undesired_contacts=-20.,
                     stand_still=-.2,single_support=8.,lift=5.,double_support=-6.,termination=-10.)
    for k,v in overrides.items():
        if not hasattr(cfg,k):
            raise TypeError(k)
        setattr(cfg,k,v)
    if cfg.terrain!='flat':
        raise ValueError('Rollerblading currently requires flat ground')
    return cfg


def skating_offset(xp,phase,command):
    """Symmetric swizzle: toes follow outward/inward foot velocity, both skates roll.

    This is a servo target prior, never an external force or root trajectory.
    PPO learns residual balance, speed regulation and steering around it.
    """
    scale=xp.clip(command[0]/.15,0.,1.2)+xp.clip((command[0]-.18)/.15,0.,1.2)
    angle=2*xp.pi*phase
    yaw=.25*xp.cos(angle)*scale
    roll=.07*xp.sin(angle)*xp.minimum(scale,1.6)
    turn=xp.clip(command[2]/.4,-1.,1.)*3.5
    turn=turn*xp.where(scale<=1.2,1.,1.2/xp.maximum(scale,1.2))
    zero=xp.asarray(0.)
    steer=-.45*command[2]
    normal=xp.stack([-yaw+steer,roll*(1.-turn),zero,zero,zero,yaw+steer,-roll*(1.+turn),zero,zero,zero,*([zero]*9)])
    # A support-leg target brings the stance skate under the centre of mass;
    # the opposite knee folds to lift all three wheels. Only servo targets move.
    amount=xp.clip(xp.abs(command[1]),0.,1.)
    shift=xp.clip(2.*amount,0.,1.)
    lift=xp.clip(2.*amount-1.,0.,1.)
    left=xp.stack([steer*shift,zero-.157*shift,zero,zero,zero,steer*shift,zero-.157*shift+.270*lift,zero-.35*lift,zero-.75*lift,zero+.40*lift,*([zero]*9)])
    right=xp.stack([steer*shift,zero+.157*shift-.270*lift,zero+.35*lift,zero+.75*lift,zero-.40*lift,steer*shift,zero+.157*shift,zero,zero,zero,*([zero]*9)])
    return normal*(1.-shift)+xp.where(command[1]>0,left,right)


def reflect_command(xp,command):
    return (command[1]<-.5)|((xp.abs(command[1])<.5)&(command[2]<0))


def support_terms(xp,command,contact,wheel_height):
    single=xp.abs(command[1])>.5
    left=command[1]>0
    stance=xp.where(left,contact[0],contact[1])
    swing=xp.where(left,contact[1],contact[0])
    clearance=xp.where(left,wheel_height[1],wheel_height[0])
    return dict(single_support=xp.where(single,stance*(1.-swing),0.),
                double_support=xp.where(single,swing,0.),
                lift=xp.where(single,xp.clip(clearance/.020,0.,1.),0.))


def balanced_skating_starts(model):
    """Static COM-aligned curriculum poses, never used to teleport a live bot.

    Optimise against the true ellipsoid support point and existing joint limits.
    Native evaluation and Studio always enter one-leg mode from ordinary skating.
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    data=mujoco.MjData(model)
    base=model.key('walk_ready').qpos.copy()
    acts=np.array([model.joint(n).qposadr[0] for n in ACT_JOINTS])
    wheels=[model.geom(f'left_wheel_{i}_collision').id for i in range(3)]
    swing=[model.geom(f'right_wheel_{i}_collision').id for i in range(3)]
    def objective(x):
        angle,stance,free,z=x
        data.qpos[:]=base;data.qpos[:3]=[0.,0.,z]
        data.qpos[3:7]=np.roll(Rotation.from_rotvec([0.,angle,0.]).as_quat(),1)
        q=base[acts].copy();q[1]=stance;q[6]=free;q[7:10]+=[-.35,-.75,.40]
        data.qpos[acts]=q;mujoco.mj_forward(model,data)
        g=wheels[1];R=data.geom_xmat[g].reshape(3,3)
        A=R@np.diag(model.geom_size[g]**2)@R.T
        point=data.geom_xpos[g]-A[:,2]/np.sqrt(A[2,2])
        com=data.subtree_com[model.body('torso').id]
        clearance=(data.geom_xpos[swing,2]-WHEEL_RADIUS*.001).min()
        return [(com[0]-point[0])*100.,point[2]*100.,max(.020-clearance,0.)*100.,
                angle*.05,(stance+.157)*.05,(free-.113)*.05]
    fit=least_squares(objective,[.115,-.157,.113,.175+SOLE_LIFT*.001],
                      bounds=([-.4,-.28,-.27,.15],[.4,.27,.28,.24]))
    objective(fit.x);left=data.qpos.copy()
    index,sign=mirror_layout(model)
    right=left.copy();right[acts]=left[acts][index]*sign
    right[3:7]=left[3:7]*[1,1,-1,-1]
    return np.stack([left,right])


def skating_terms(xp,R,qpos,qvel,cmd,action,last_action,default_leg,leg_qpos,leg_qvel,
                  force,force_max,height,contact,lateral_slip,rolling_slip,phase):
    yaw=xp.arctan2(-R[1,1],-R[0,1]); c,s=xp.cos(yaw),xp.sin(yaw)
    fwd,left=c*qvel[0]+s*qvel[1],-s*qvel[0]+c*qvel[1]
    w=R@qvel[3:6]
    sq=lambda x:xp.sum(x*x)
    moving=xp.abs(cmd[0])+xp.abs(cmd[2])>.03
    single=xp.abs(cmd[1])>.5
    return dict(tracking_lin_vel=xp.exp(-((cmd[0]-fwd)**2+left**2)/xp.where(moving,xp.where(single,.005,.025),.0005)),
                tracking_ang_vel=xp.exp(-(cmd[2]-w[2])**2/.04)*xp.where(single,.2,1.),
                forward_progress=xp.where(moving,xp.clip(fwd,-.3,.4),0.),
                idle_motion=xp.where(moving,0.,fwd**2+left**2),alive=xp.asarray(1.),
                orientation=sq(R[2,:2]),base_height=(qpos[2]-height)**2,
                lin_vel_z=qvel[2]**2,ang_vel_xy=sq(w[:2]),
                action_rate=sq(action-last_action),torques=sq(force/force_max),
                joint_vel=sq(qvel[leg_qvel]),lateral_slip=lateral_slip,rolling_slip=rolling_slip,
                support=xp.asarray(xp.any(contact),dtype=float),undesired_contacts=xp.asarray(0.),
                stride_pose=xp.exp(-sq(qpos[leg_qpos]-default_leg-skating_offset(xp,phase,cmd)[:10])/.08),
                stand_still=xp.where(moving,0.,sq(qpos[leg_qpos]-default_leg)))


def mirror_layout(model):
    """Actuator permutation/signs for reflection in Harambot's sagittal plane."""
    data=mujoco.MjData(model)
    mujoco.mj_kinematics(model,data)
    names=list(ACT_JOINTS)
    def other(name):
        if name.startswith('left_'): return name.replace('left_','right_',1)
        if name.startswith('right_'): return name.replace('right_','left_',1)
        return name
    index=np.array([names.index(other(n)) for n in names])
    dots=np.array([np.dot(data.xaxis[model.joint(n).id],
                         data.xaxis[model.joint(other(n)).id]*[1,-1,-1]) for n in names])
    if np.any(np.abs(dots)<.999):
        raise ValueError('Joint axes no longer support the skating reflection')
    return index,np.sign(dots).astype(np.float32)


def mirror_observation(xp,obs,index,sign):
    # Gyro is an axial vector; gravity is polar. Forward speed and the
    # symmetric swizzle phase are invariant. Joint states/actions swap sides.
    factors=xp.asarray([1,-1,-1,-1,1,1,1,-1,-1],dtype=obs.dtype)
    return xp.concatenate([obs[:9]*factors,
                           *[obs[k:k+19][index]*sign for k in (9,28,47)],obs[-3:]])


class RollerbladeEnv(MicoWalkEnv):
    def __init__(self,config=None,**kwargs):
        kwargs.pop('xml_path',None)
        super().__init__(config=config or skating_config(),xml_path=SKATING_XML,**kwargs)
        self.wheel_geoms=np.array([self.model.geom(f'{side}_wheel_{i}_collision').id
                                  for side in ('left','right') for i in range(3)])
        self.wheel_bodies=self.model.geom_bodyid[self.wheel_geoms]
        self.wheel_dofs=np.array([self.model.joint(f'{side}_wheel_{i}').dofadr[0]
                                 for side in ('left','right') for i in range(3)])
        self._geom_kind[self.wheel_geoms]=[1,1,1,2,2,2]
        # A frame scraping the floor is an undesired contact, never wheel support.
        for side in ('left','right'):
            self._geom_kind[self.model.geom(f'{side}_skate_frame_collision').id]=4
            for i in range(2):
                self._geom_kind[self.model.geom(f'{side}_skate_fairing_collision_{i}').id]=4
        self.task_name='rollerblade'
        self.mirror_index,self.mirror_sign=mirror_layout(self.model)

    def _contacts(self,hands=False):
        contact,fatal,undesired,head=super()._contacts(hands)
        # Skating permits wheel support only. A palm, knee or cradle on the
        # floor is a failed glide, even if the opposite skate is lifted.
        return contact,bool(fatal or undesired>0),undesired,head

    def reset(self,**kwargs):
        obs,info=super().reset(**kwargs)
        if self.fixed_command is None and abs(self.command[1])>.5 and self.np_random.uniform()<.75:
            if not hasattr(self,'_support_starts'):
                self._support_starts=balanced_skating_starts(self.model)
            pose=self._support_starts[int(self.command[1]<0)].copy()
            yaw=self.data.qpos[3:7].copy()
            mujoco.mju_mulQuat(pose[3:7],yaw,pose[3:7].copy())
            self.data.qpos[:]=pose
            self.data.qvel[:]=0.
            mujoco.mj_kinematics(self.model,self.data)
            self.data.qvel[:3]=-self.command[0]*self._base_rotation()[:,1]
            self.data.qvel[self.wheel_dofs]=self.command[0]/(WHEEL_RADIUS*.001)
            self.goal=float(self.command[1])
            self.targets=self.data.qpos[self.act_qpos].copy()
            if self.guard is not None:self.guard.reset(self.targets)
            self._set_ctrl();mujoco.mj_forward(self.model,self.data)
            obs=self._obs()
        return obs,info

    def apply_action(self,action):
        if reflect_command(np,self.command):
            action=np.asarray(action)[self.mirror_index]*self.mirror_sign
        return super().apply_action(action)

    def _action_base(self):
        cmd=self.command.copy();cmd[1]=self.goal
        return self.default_act+skating_offset(np,self.phase,cmd)

    def _obs(self):
        obs=super()._obs()
        yaw=heading_yaw(self._base_rotation())
        # The otherwise-unused posture-goal slot is skating speed feedback.
        obs[-1]=4.*(np.cos(yaw)*self.data.qvel[0]+np.sin(yaw)*self.data.qvel[1])
        if np.linalg.norm(self.command)<.01:
            obs[-3:-1]=[0.,1.]  # no residual gait cycling while holding still
        if reflect_command(np,self.command):
            obs=mirror_observation(np,obs,self.mirror_index,self.mirror_sign)
        return obs

    def _sample_command(self):
        super()._sample_command()
        if self.fixed_command is None and self.command[0]>.01:
            single=self.np_random.uniform()<.5
            self.command[1]=self.np_random.choice([-1.,1.]) if single else 0.
            self.command[2]=0. if single else self.np_random.choice([-.35,0.,.35])

    def _walk_terms(self,action,contact,undesired):
        lateral=rolling=0.
        for i,gid in enumerate(self.wheel_geoms):
            active=np.any((self.data.contact.geom1==gid)|(self.data.contact.geom2==gid))
            if active:
                vel=np.zeros(6)
                mujoco.mj_objectVelocity(self.model,self.data,mujoco.mjtObj.mjOBJ_BODY,
                                        int(self.wheel_bodies[i]),vel,0)
                R=self.data.xmat[self.model.body_parentid[self.wheel_bodies[i]]].reshape(3,3)
                # World velocity at the bottom of the rotating wheel. Rolling cancels
                # centre translation; lateral translation cannot be cancelled by spin.
                v=vel[3:]+np.cross(vel[:3],np.array([0,0,-WHEEL_RADIUS*.001]))
                lateral+=float(v@R[:,0])**2
                rolling+=float(v@R[:,1])**2
        terms=skating_terms(np,self._base_rotation(),self.data.qpos,self.data.qvel,self.command,
                            action,self.last_action,self.default_leg,self.leg_qpos,self.leg_qvel,
                            self.data.actuator_force[self.act_ids],self.force_max,self.base_height_target,
                            contact,lateral,rolling,self.phase)
        terms['undesired_contacts']=float(undesired)
        heights=(self.data.geom_xpos[self.wheel_geoms,2].reshape(2,3)-WHEEL_RADIUS*.001).min(axis=1)
        terms.update(support_terms(np,self.command,contact.astype(float),heights))
        self.goal=float(self.goal+np.clip(self.command[1]-self.goal,-self.dt*.5,self.dt*.5))
        return terms

    def studio_qpos(self):
        # Passive wheels are interleaved with robot joints: remap by name, never slice.
        if not hasattr(self,'_studio_map'):
            base=mujoco.MjModel.from_xml_path(str(SCENE_XML))
            source=np.array([self.model.joint(base.joint(j).name).qposadr[0] for j in range(1,base.njnt)])
            self._studio_map=(base.qpos0.copy(),base.jnt_qposadr[1:].copy(),source)
        template,dest,source=self._studio_map
        q=template.copy();q[:7]=self.data.qpos[:7]
        q[dest]=self.data.qpos[source]
        return q

    def display_poses(self):
        return {f'{side}_rollerblade_display':np.r_[self.data.xpos[self.model.body(f'{side}_skate').id],
                self.data.xquat[self.model.body(f'{side}_skate').id]].tolist() for side in ('left','right')}


if __name__=='__main__':
    write_worlds()
