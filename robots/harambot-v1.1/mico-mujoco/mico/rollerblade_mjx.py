"""GPU version of the v1.1 skating task, sharing reward algebra with CPU."""
import jax.numpy as jnp
import jax
import numpy as np
from mico.mjx_env import MicoWalkMjx,quat_mul
from mico.rollerblade import RollerbladeEnv, SKATING_XML, skating_terms, skating_offset, mirror_layout, mirror_observation, reflect_command, support_terms, balanced_skating_starts
from mico.rollerblade_spec import WHEEL_RADIUS


class RollerbladeMjx(MicoWalkMjx):
    def __init__(self, config=None, **kwargs):
        kwargs.pop('xml_path',None)
        super().__init__(config=config,xml_path=SKATING_XML,ref_factory=RollerbladeEnv,**kwargs)
        m=self.mj_model
        self.skate_wheel_bodies=[m.body(f'{s}_wheel_{i}').id for s in ('left','right') for i in range(3)]
        self.skate_wheel_geoms=[m.geom(f'{s}_wheel_{i}_collision').id for s in ('left','right') for i in range(3)]
        self.skate_chassis=[int(m.body_parentid[b]) for b in self.skate_wheel_bodies]
        self.skate_root=m.body('torso').id
        index,sign=mirror_layout(m)
        self.mirror_index,self.mirror_sign=jnp.asarray(index),jnp.asarray(sign)
        self.skate_contact_adr=[int(m.sensor_adr[m.sensor(f'floor_contact_{m.geom("floor").id}_{m.geom(g).name}').id]) for g in self.skate_wheel_geoms]
        self.support_starts=jnp.asarray(balanced_skating_starts(m))

    def reset(self,rng,data=None):
        state=super().reset(rng,data)
        seeded=self._seed_support(state.info['command'],state.info['rng'])
        goal=jnp.where(seeded,state.info['command'][1],0.).astype(jnp.float32)
        return state.replace(info=dict(state.info,goal=goal))

    def _seed_support(self,command,rng):
        return (jnp.abs(command[1])>.5)&(jax.random.uniform(jax.random.fold_in(rng,834))<.75)

    def _contacts(self,data,hands=False):
        contact,fatal,undesired,head=super()._contacts(data,hands)
        return contact,fatal|(undesired>0),undesired,head

    def initial_pose(self,qpos,qvel,command,rng):
        use=self._seed_support(command,rng)
        pose=self.support_starts[(command[1]<0).astype(jnp.int32)]
        pose=pose.at[3:7].set(quat_mul(qpos[3:7],pose[3:7]))
        w,x,y,z=qpos[3:7]
        forward=jnp.array([2*(w*z-x*y),-(1-2*(x*x+z*z)),0.])
        velocity=jnp.zeros_like(qvel).at[:3].set(command[0]*forward)
        dofs=jnp.asarray([self.mj_model.joint(f'{s}_wheel_{i}').dofadr[0] for s in ('left','right') for i in range(3)])
        velocity=velocity.at[dofs].set(command[0]/(WHEEL_RADIUS*.001))
        return jnp.where(use,pose,qpos),jnp.where(use,velocity,qvel)

    def transform_action(self,action,info):
        mirrored=action[self.mirror_index]*self.mirror_sign
        return jnp.where(reflect_command(jnp,info['command']),mirrored,action)

    def _sample_command(self,key):
        command=super()._sample_command(key)
        mode=jax.random.randint(jax.random.fold_in(key,431),(),0,4)
        single=(mode<2)&(command[0]>.01)
        turn=jax.random.randint(jax.random.fold_in(key,432),(),-1,2)*.35
        return command.at[1].set(jnp.where(single,jnp.where(mode==0,1.,-1.),0.)).at[2].set(jnp.where(single|(command[0]<.01),0.,turn))

    def modify_action_base(self,base,info):
        cmd=info['command'].at[1].set(info['goal'])
        return self.default_act+skating_offset(jnp,info["phase"],cmd)

    def _obs(self,data,info,key):
        obs=super()._obs(data,info,key)
        R=data.xmat[self.torso_id]
        yaw=jnp.arctan2(-R[1,1],-R[0,1])
        speed=jnp.cos(yaw)*data.qvel[0]+jnp.sin(yaw)*data.qvel[1]
        obs=obs.at[-1].set(4.*speed)
        obs=obs.at[-3:-1].set(jnp.where(jnp.linalg.norm(info['command'])<.01,jnp.array([0.,1.]),obs[-3:-1]))
        mirrored=mirror_observation(jnp,obs,self.mirror_index,self.mirror_sign)
        return jnp.where(reflect_command(jnp,info['command']),mirrored,obs)

    def _walk_terms(self,data,info,action,contact,undesired):
        lateral=rolling=jnp.asarray(0.)
        for i,(body,geom) in enumerate(zip(self.skate_wheel_bodies,self.skate_wheel_geoms)):
            # cvel translation is at subtree COM, so shift to each wheel centre,
            # then to the bottom contact point, using the complete angular velocity.
            cv=data.cvel[body]
            point=data.geom_xpos[geom]+jnp.array([0.,0.,-WHEEL_RADIUS*.001])
            v=cv[3:]+jnp.cross(cv[:3],point-data.subtree_com[self.skate_root])
            R=data.xmat[self.skate_chassis[i]]
            lateral+=jnp.where(data.sensordata[self.skate_contact_adr[i]]>0,jnp.dot(v,R[:,0])**2,0.)
            rolling+=jnp.where(data.sensordata[self.skate_contact_adr[i]]>0,jnp.dot(v,R[:,1])**2,0.)
        terms=skating_terms(jnp,data.xmat[self.torso_id],data.qpos,data.qvel,info['command'],
                            action,info['last_action'],self.default_leg,self.leg_qpos,self.leg_qvel,
                            data.actuator_force[self.act_ids],self.force_max,self.base_height_target,
                            contact,lateral,rolling,info["phase"])
        terms['undesired_contacts']=undesired.astype(jnp.float32)
        heights=jnp.min(data.geom_xpos[jnp.asarray(self.skate_wheel_geoms),2].reshape(2,3)-WHEEL_RADIUS*.001,axis=1)
        terms.update(support_terms(jnp,info['command'],contact.astype(jnp.float32),heights))
        info=dict(info,goal=info['goal']+jnp.clip(info['command'][1]-info['goal'],-self.dt*.5,self.dt*.5))
        return terms,info
