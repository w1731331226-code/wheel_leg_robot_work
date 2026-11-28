"""Legacy VMC/LQR/jump logic fed exclusively by public estimated feedback.

Nominal kinematic COM is not a simulator observation. Contact tuples are explicit
confidence proxies for the old boolean interface, never measured force/contact
labels. Known-horizontal-reference sensing remains a declared limitation.
"""
from types import SimpleNamespace
import mujoco
import numpy as np

from wheelleg_warp.autonomy import lidar_precontact,precontact_jump,proprioception
import wheelleg_sim as sim


class RangeSupportTimeout(RuntimeError):
    """The short IMU/encoder propagation window expired during a jump."""


class ContactConfidence:
    def __init__(self,*,immediate_model_unload=False):
        self.contact=np.zeros(2,dtype=bool);self.acquire=np.zeros(2);self.release=np.zeros(2)
        self.previous_time=None;self.previous_vz=None;self.reliable_duration=0.
        self.immediate_model_unload=bool(immediate_model_unload)
        self.recovery_lengths=np.full(2,.30);self.recovery_roll=self.recovery_pitch=0.
        self.recovery_reference_changed=False

    def set_recovery_reference(self,lengths_m,*,roll_rad=0.,pitch_rad=0.):
        lengths=np.asarray(lengths_m,dtype=float);angles=np.asarray([roll_rad,pitch_rad],dtype=float)
        if (lengths.shape!=(2,) or not np.isfinite(lengths).all() or np.any(lengths<.115) or np.any(lengths>.38)
            or not np.isfinite(angles).all() or np.max(abs(angles))>np.deg2rad(20.)):
            raise ValueError('Finite bounded task recovery reference required')
        if not np.array_equal(lengths,self.recovery_lengths) or roll_rad!=self.recovery_roll or pitch_rad!=self.recovery_pitch:
            self.recovery_lengths=lengths.copy();self.recovery_roll=float(roll_rad);self.recovery_pitch=float(pitch_rad)
            self.reliable_duration=0.;self.recovery_reference_changed=True

    def update(self,estimate,normal_force=None):
        stamp=float(estimate['time_s']);clear=np.asarray(estimate['wheel_clearance'],dtype=float)
        vz=np.asarray(estimate['wheel_center_vz'],dtype=float);accel=np.asarray(estimate['accel'],dtype=float)
        if not np.isfinite(stamp) or clear.shape!=(2,) or vz.shape!=(2,) or accel.shape!=(3,) or not all(np.isfinite(x).all() for x in (clear,vz,accel)):
            raise ValueError('Finite public time,clearances,wheel velocities and IMU required')
        dt=0. if self.previous_time is None else stamp-self.previous_time
        if self.previous_time is not None and not 0<dt<=.02:raise ValueError('Monotonic public contact clock required')
        acceleration=np.zeros(2) if self.previous_vz is None else (vz-self.previous_vz)/dt
        specific=float(np.linalg.norm(accel))
        candidate=(clear<=.001)&((abs(vz)<=.20)|(acceleration>=15.))&(specific>=7.)
        unloaded=(clear>=.003)|((clear>.0005)&(specific<3.))
        # Total COM support can vanish before the still-extending wheels gain3mm clearance.
        if normal_force is not None and normal_force['unloaded_while_rising']:unloaded[:]=True
        candidate[unloaded]=False
        if self.previous_time is None:
            self.contact=candidate.copy()  # Declared stationary supported start, checked against actual public channels.
        else:
            self.acquire=np.where(candidate,self.acquire+dt,0.)
            self.release=np.where(unloaded,self.release+dt,0.)
            self.contact=np.where(self.contact,self.release<.001-1e-9,self.acquire>=.001-1e-9)
        if self.immediate_model_unload and normal_force is not None and normal_force['unloaded_while_rising']:
            # Revoking a support hypothesis must precede continued thrust; acquiring load still needs a hold.
            self.contact[:]=False;self.acquire[:]=0.
        lengths=np.array([sim.fk_joints(*q)['leg_len'] for q in estimate['joint_position']])
        rotation=estimate['pose_world'][:3,:3]
        pitch=np.arcsin(np.clip(-rotation[2,0],-1,1));roll=np.arctan2(rotation[2,1],rotation[2,2])
        stable=bool(self.contact.all() and np.linalg.norm(estimate['velocity_world'])<=.05
            and max(abs(roll-self.recovery_roll),abs(pitch-self.recovery_pitch))<=np.deg2rad(5.)
            and abs(lengths-self.recovery_lengths).max()<=.01)
        recovery_dt=0. if self.recovery_reference_changed else dt
        self.reliable_duration=self.reliable_duration+recovery_dt if stable else 0.
        self.recovery_reference_changed=False
        self.previous_time=stamp;self.previous_vz=vz.copy()
        return dict(contact=self.contact.copy(),near_reference=candidate,unload_evidence=unloaded,
            wheel_vertical_acceleration=acceleration,specific_force=specific,
            stable_support_duration_s=float(self.reliable_duration),support_recovery_candidate=bool(self.reliable_duration>=1.-1e-9))


class NominalJumpGeometry:
    """Owned kinematic workspace; only encoder-derived closed-chain branch state."""
    def __init__(self,model):
        self.model=model;self.data=mujoco.MjData(model)
        self.stand=model.key_qpos[model.keyframe('stand').id].copy()
        self.qids={name:int(model.jnt_qposadr[model.joint(name).id]) for name in
            ('alphaL','betaL','passA_L','passC_L','alphaR','betaR','passA_R','passC_R','wheel1','wheel2')}

    def centre_of_mass(self,estimate):
        q=self.data.qpos;q[:]=self.stand;q[:3]=estimate['position_world'];q[3:7]=estimate['quaternion_wxyz']
        for i,side in enumerate(('L','R')):
            a,b=np.asarray(estimate['joint_position'][i],dtype=float);fk=sim.fk_joints(a,b)
            first=sim.L1*np.array([np.cos(sim.PHI1_STAND-a),np.sin(sim.PHI1_STAND-a)])
            second=np.array([sim.L5,0.])+sim.L4*np.array([np.cos(sim.PHI4_STAND-b),np.sin(sim.PHI4_STAND-b)])
            point=np.array([fk['xC'],fk['zC']])
            av=self.model.body_pos[self.model.body('wheel'+side).id][[0,2]]
            cv=self.model.site_pos[self.model.site('couplerB_'+side+'_end').id][[0,2]]
            passive_a=np.arctan2(av[1],av[0])-np.arctan2(*(point-first)[::-1])-a
            passive_c=np.arctan2(cv[1],cv[0])-np.arctan2(*(point-second)[::-1])-b
            for name,value in [('alpha'+side,a),('beta'+side,b),('passA_'+side,passive_a),('passC_'+side,passive_c),('wheel'+str(i+1),estimate['wheel_angle'][i])]:
                q[self.qids[name]]=value
        mujoco.mj_kinematics(self.model,self.data);mujoco.mj_comPos(self.model,self.data)
        return self.data.subtree_com.copy()

    def relative_motion(self,estimate):
        """Closed-chain COM relative velocity, using only active encoder velocities."""
        from state_estimation import leg_kinematics
        self.data.qvel[:]=0.
        for i,side in enumerate(('L','R')):
            a,b=estimate['joint_position'][i];da,db=estimate['joint_velocity'][i]
            _,dc,parent_rate,_=leg_kinematics(estimate['joint_position'][i],estimate['joint_velocity'][i])
            fk=sim.fk_joints(a,b);point=np.array([fk['xC'],fk['zC']])
            second=np.array([sim.L5,0.])+sim.L4*np.array([np.cos(sim.PHI4_STAND-b),np.sin(sim.PHI4_STAND-b)])
            second_rate=sim.L4*np.array([np.sin(sim.PHI4_STAND-b),-np.cos(sim.PHI4_STAND-b)])*db
            cd=point-second;dcd=dc-second_rate
            pass_c=-(cd[0]*dcd[1]-cd[1]*dcd[0])/(cd@cd)-db
            for name,value in [('alpha'+side,da),('beta'+side,db),('passA_'+side,parent_rate-da),('passC_'+side,pass_c),('wheel'+str(i+1),estimate['wheel_speed'][i])]:
                self.data.qvel[self.model.jnt_dofadr[self.model.joint(name).id]]=value
        jacobian=np.zeros((3,self.model.nv));mujoco.mj_jacSubtreeCom(self.model,self.data,jacobian,self.model.body('chassis').id)
        rotation=estimate['pose_world'][:3,:3]
        relative=rotation.T@(self.data.subtree_com[self.model.body('chassis').id]-estimate['position_world'])
        relative_velocity=rotation.T@(jacobian@self.data.qvel)
        return relative,relative_velocity


class ComSupportResidual:
    """Nominal Newton residual M(aCOM_z+g), not a measured wheel force."""
    def __init__(self,mass,*,derivative_order=1):
        if derivative_order not in (1,2):raise ValueError('Causal derivative order1 or2 required')
        self.mass=float(mass);self.previous_time=None;self.previous_gyro=None;self.previous_relative_velocity=None
        self.order=derivative_order;self.older_time=None;self.older_gyro=None;self.older_relative_velocity=None

    def update(self,estimate,relative,relative_velocity):
        stamp=float(estimate['time_s']);gyro=np.asarray(estimate['gyro']);dt=0. if self.previous_time is None else stamp-self.previous_time
        if self.previous_time is not None and not 0<dt<=.02:raise ValueError('Monotonic COM residual clock required')
        if self.previous_time is None:
            result=None
        else:
            alpha=(gyro-self.previous_gyro)/dt
            acceleration_relative=(relative_velocity-self.previous_relative_velocity)/dt
            if self.order==2 and self.older_time is not None:
                previous_dt=self.previous_time-self.older_time
                coefficients=np.array([(2*dt+previous_dt)/(dt*(dt+previous_dt)),
                    -(dt+previous_dt)/(dt*previous_dt),dt/(previous_dt*(dt+previous_dt))])
                alpha=coefficients@np.array([gyro,self.previous_gyro,self.older_gyro])
                acceleration_relative=coefficients@np.array([relative_velocity,self.previous_relative_velocity,self.older_relative_velocity])
            imu_offset=np.array([.075,0.,0.])
            specific_base=estimate['accel']-np.cross(alpha,imu_offset)-np.cross(gyro,np.cross(gyro,imu_offset))
            specific_com=(specific_base+np.cross(alpha,relative)+np.cross(gyro,np.cross(gyro,relative))
                +2*np.cross(gyro,relative_velocity)+acceleration_relative)
            normal=self.mass*float((estimate['pose_world'][:3,:3]@specific_com)[2])
            unloaded=bool(normal<.05*self.mass*9.81 and estimate['velocity_world'][2]>.20
                and np.min(estimate['wheel_clearance'])>-.001)
            result=dict(normal_force_proxy_N=normal,unloaded_while_rising=unloaded,
                relative_com_acceleration=acceleration_relative.copy())
        self.older_time=self.previous_time;self.older_gyro=self.previous_gyro;self.older_relative_velocity=self.previous_relative_velocity
        self.previous_time=stamp;self.previous_gyro=gyro.copy();self.previous_relative_velocity=relative_velocity.copy()
        return result


class JumpFeedback:
    def __init__(self,model,estimate,confidence,geometry,*,com=None):
        self.qpos=np.full(model.nq,np.nan);self.qvel=np.full(model.nv,np.nan)
        self.qpos[:3]=estimate['position_world'];self.qpos[3:7]=estimate['quaternion_wxyz']
        self.qvel[:3]=estimate['velocity_world'];self.qvel[3:6]=estimate['gyro']
        for side,names in enumerate(proprioception.JOINTS):
            for i,name in enumerate(names):
                joint=model.joint(name).id;self.qpos[model.jnt_qposadr[joint]]=estimate['joint_position'][side,i]
                self.qvel[model.jnt_dofadr[joint]]=estimate['joint_velocity'][side,i]
        for i,name in enumerate(('wheel1','wheel2')):
            joint=model.joint(name).id;self.qpos[model.jnt_qposadr[joint]]=estimate['wheel_angle'][i]
            self.qvel[model.jnt_dofadr[joint]]=estimate['wheel_speed'][i]
        self.sensordata=np.full(model.nsensordata,np.nan)
        self._sensors={k:np.asarray(estimate[v],dtype=float).copy() for k,v in [('body_gyro','gyro'),('body_accel','accel')]}
        for name,value in self._sensors.items():
            start=int(model.sensor(name).adr[0]);self.sensordata[start:start+3]=value
        # Only the old wheel_contact boolean reader consumes these proxies. No contact force API is used.
        self.contact=tuple(SimpleNamespace(geom1=model.geom('wheel_collide_'+side).id,geom2=model.geom('floor').id)
            for i,side in enumerate(('L','R')) if confidence['contact'][i])
        self.ncon=len(self.contact);self.ctrl=np.zeros(model.nu);self.subtree_com=geometry.centre_of_mass(estimate) if com is None else com

    def sensor(self,name):return SimpleNamespace(data=self._sensors[name])


class SensorJumpControl(lidar_precontact.LidarPrecontact):
    def __init__(self,model,*,use_com_force=False,force_derivative_order=1,immediate_model_unload=False,nominal_wheel_model=None):
        super().__init__(closed_loop=True)
        self.confidence=ContactConfidence(immediate_model_unload=immediate_model_unload);self.geometry=NominalJumpGeometry(model);self.contact_estimate=None;self.feedback=None
        self.support_residual=ComSupportResidual(model.body_mass.sum(),derivative_order=force_derivative_order) if use_com_force else None
        self.normal_force_estimate=None
        self._posture_recovery_active=False
        if nominal_wheel_model is not None:
            nominal=nominal_wheel_model
            if ((model.nq,model.nv,model.nu)!=(nominal.nq,nominal.nv,nominal.nu)
                or model.body('chassis').id!=nominal.body('chassis').id
                or not np.array_equal(model.jnt_qposadr,nominal.jnt_qposadr)
                or not np.array_equal(model.jnt_dofadr,nominal.jnt_dofadr)
                or [mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,i) for i in range(model.njnt)]
                   !=[mujoco.mj_id2name(nominal,mujoco.mjtObj.mjOBJ_JOINT,i) for i in range(nominal.njnt)]):
                raise ValueError('Nominal wheel model must share robot joint layout and chassis index')
            from wheelleg_warp.autonomy.model_wheel_height import ModelWheelHeight
            self.observer=ModelWheelHeight(nominal)
            self.geometry=NominalJumpGeometry(nominal)
            self.support_residual=ComSupportResidual(nominal.body_mass.sum(),derivative_order=force_derivative_order) if use_com_force else None

    def allows_propagated_height(self, estimate):
        return False

    def evaluate(self,model,estimate,state):
        self.estimate=estimate
        posture=getattr(state,'ground_posture',None)
        if posture is not None:
            posture.validate_for(state)
            self.confidence.set_recovery_reference(posture.target_lengths_m,roll_rad=posture.target_roll_rad)
            self._posture_recovery_active=True
        elif self._posture_recovery_active:
            self.confidence.set_recovery_reference((.30,.30))
            self._posture_recovery_active=False
        com=self.geometry.centre_of_mass(estimate)
        self.normal_force_estimate=None
        relative=rate=None
        if self.support_residual is not None:
            relative,rate=self.geometry.relative_motion(estimate)
            self.normal_force_estimate=self.support_residual.update(estimate,relative,rate)
        self.contact_estimate=self.confidence.update(estimate,self.normal_force_estimate)
        if state.jp in ('JUMP','FLY') and (not np.isfinite(estimate['lidar_age_s']) or estimate['lidar_age_s']>.05):
            if not self.allows_propagated_height(estimate):
                raise RangeSupportTimeout('Sensor jump lost fresh known-reference range support')
        self.feedback=JumpFeedback(model,estimate,self.contact_estimate,self.geometry,com=com)
        request=getattr(self,'request_thrust_end',None)
        self.feedback.thrust_stop_requested=False if request is None else request(estimate,state,relative,rate,model.opt.timestep)
        precontact_jump.PrecontactJump.__call__(self,model,self.feedback,state)
        return self.feedback.ctrl.copy()

    def __call__(self,model,data,state):
        self.packet=proprioception.capture_sensors(model,data);self.scan_packet=self.stream.capture(model,data)
        estimate=self.observer.update(self.packet,self.scan_packet)
        data.ctrl[:]=self.evaluate(model,estimate,state)
