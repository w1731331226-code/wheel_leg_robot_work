"""Public IMU/encoder propagation with gated known-flat support corrections.

This extends the declared flat start/landing domain, not arbitrary terrain. No
phase/contact labels or simulator base state are accepted as estimator inputs.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from wheelleg_warp.autonomy import proprioception as prop
from state_estimation import leg_kinematics
import wheelleg_sim as sim


def wheel_kinematics(values, rotation, position, velocity):
    centres = []; speeds = []; heights = []; rolling = []
    axis_z = float(rotation.as_matrix()[2,1])
    extent = np.sqrt(prop.hw.WHEEL_RADIUS**2*(1.-axis_z**2)+(prop.hw.WHEEL_WIDTH/2)**2*axis_z**2)
    for i, sign in enumerate((-1, 1)):
        leg, relative, parent_rate, _ = leg_kinematics(values['joint_position'][i], values['joint_velocity'][i])
        offset = np.array([sim.L5/2+leg[0],sign*prop.hw.TRACK_WIDTH/2,leg[1]])
        relative_world = rotation.apply(np.cross(values['gyro'],offset)+[relative[0],0.,relative[1]])
        centre = position+rotation.apply(offset)
        centres.append(centre);speeds.append(velocity+relative_world)
        heights.append(extent-rotation.apply(offset)[2])
        omega = rotation.apply(values['gyro']+[0.,parent_rate+values['wheel_speed'][i],0.])
        rolling.append(prop.hw.WHEEL_RADIUS*np.cross(omega,[0.,0.,1.])-relative_world)
    return np.asarray(centres),np.asarray(speeds),np.asarray(heights),np.asarray(rolling),extent


class InertialBridge:
    def __init__(self):
        self.rotation=Rotation.identity();self.position=None;self.velocity=np.zeros(3)
        self.previous_time=None;self.previous_gyro=np.zeros(3);self.previous_acceleration=None

    def wheel_state(self,values,position,velocity):
        return wheel_kinematics(values,self.rotation,position,velocity)

    def update(self,packet):
        shapes=dict(gyro=(3,),accel=(3,),joint_position=(2,2),joint_velocity=(2,2),wheel_speed=(2,),wheel_angle=(2,))
        values={k:np.asarray(packet[k],dtype=float).copy() for k in shapes};stamp=float(packet['time_s'])
        if not np.isfinite(stamp) or any(values[k].shape!=shape or not np.isfinite(values[k]).all() for k,shape in shapes.items()):
            raise ValueError('Finite timestamped whitelist IMU/encoders required')
        dt=0. if self.previous_time is None else stamp-self.previous_time
        if self.previous_time is not None and not 0.<dt<=.02:
            raise ValueError('Monotonic sensor interval in(0,.02]s required')
        gyro=values['gyro'];accel=values['accel'];previous_velocity=self.velocity.copy()
        if dt:self.rotation=self.rotation*Rotation.from_rotvec(.5*(self.previous_gyro+gyro)*dt)
        alpha=(gyro-self.previous_gyro)/dt if dt else np.zeros(3)
        r=np.array([.075,0.,0.])
        lever=np.cross(alpha,r)+np.cross(gyro,np.cross(gyro,r))
        acceleration=self.rotation.apply(accel-lever)-[0.,0.,9.81]
        if self.position is None:
            _,_,heights,_,_=self.wheel_state(values,np.zeros(3),self.velocity)
            self.position=np.array([0.,0.,np.mean(heights)])  # Known level, stationary flat start.
        if self.previous_acceleration is not None:
            self.velocity+=.5*(self.previous_acceleration+acceleration)*dt
        predicted_position=self.position+.5*(previous_velocity+self.velocity)*dt
        centres,_,heights,rolling,extent=self.wheel_state(values,predicted_position,self.velocity)
        clear=centres[:,2]-extent
        support=bool(np.ptp(heights)<.004 and abs(clear).max()<.008 and abs(self.velocity[2])<.1
            and abs(values['joint_velocity']).max()<=1. and np.linalg.norm(acceleration)<3.
            and np.linalg.norm(accel)>7. and np.linalg.norm(rolling-self.velocity,axis=1).max()<.2)
        weight=1.-np.exp(-dt/.03) if dt else 1.
        if support:
            self.velocity+=weight*(rolling.mean(axis=0)-self.velocity)
        self.position+=.5*(previous_velocity+self.velocity)*dt
        if support:
            self.position[2]+=weight*(heights.mean()-self.position[2])
        if (support and abs(values['wheel_speed']).max()<.1 and abs(values['joint_velocity']).max()<.1
                and abs(np.linalg.norm(accel)-9.81)<.3 and dt):
            measured_up=self.rotation.apply(accel/np.linalg.norm(accel))
            self.rotation=Rotation.from_rotvec(np.cross(measured_up,[0.,0.,1.])*dt/.5)*self.rotation
        centres,speeds,_,_,extent=self.wheel_state(values,self.position,self.velocity)
        self.previous_time=stamp;self.previous_gyro=gyro.copy();self.previous_acceleration=acceleration.copy()
        transform=np.eye(4);transform[:3,:3]=self.rotation.as_matrix();transform[:3,3]=self.position
        return dict(**values,time_s=stamp,position_world=self.position.copy(),velocity_world=self.velocity.copy(),
            pose_world=transform,quaternion_wxyz=self.rotation.as_quat()[[3,0,1,2]],
            wheel_clearance=centres[:,2]-extent,wheel_center_vz=speeds[:,2],support_correction=support,
            domain='Known flat start/landing; gated support and free inertial propagation, ideal sensor prototype')
