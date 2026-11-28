"""IMU/encoder odometry for a declared flat, two-wheel-supported operating domain.

No terrain/contact oracle is consumed. Rolling constraints and level stationary
initialization are explicit priors; stairs, slipping and flight need another estimator.
"""
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from wheelleg_warp.autonomy.lidar_sensor import hw
import wheelleg_sim as sim
from state_estimation import leg_kinematics

JOINTS = (('alphaL', 'betaL'), ('alphaR', 'betaR'))
Q_SENSORS = (('alpha_L', 'beta_L'), ('alpha_R', 'beta_R'))


def capture_sensors(model, data):
    """Ideal simulated encoder/IMU channels only; no base state or contact reads."""
    return dict(time_s=float(data.time),
        gyro=data.sensor('body_gyro').data.copy(), accel=data.sensor('body_accel').data.copy(),
        joint_position=np.array([[data.sensor(n).data[0] for n in side] for side in Q_SENSORS]),
        joint_velocity=np.array([[data.qvel[model.jnt_dofadr[model.joint(n).id]] for n in side]
                                 for side in JOINTS]),
        wheel_speed=np.array([data.sensor(n).data[0] for n in ('wheel_joint_speed1', 'wheel_joint_speed2')]),
        wheel_angle=np.array([data.sensor(n).data[0] for n in ('wheel_joint_angle1', 'wheel_joint_angle2')]))


class FlatProprioception:
    """Level start, local x/y/yaw origin zero, known flat floor z=0; IMU plus gated rolling."""
    def __init__(self):
        self.rotation = Rotation.identity()
        self.position_xy = np.zeros(2)
        self.previous_time = None
        self.previous_gyro = np.zeros(3)
        self.previous_velocity = np.zeros(3)
        self.previous_acceleration = None
        self.velocity_world = np.zeros(3)

    def update(self, packet):
        shapes = dict(gyro=(3,), accel=(3,), joint_position=(2, 2), joint_velocity=(2, 2),
                      wheel_speed=(2,), wheel_angle=(2,))
        values = {name: np.asarray(packet[name], dtype=float) for name in shapes}
        stamp = float(packet['time_s'])
        if (not np.isfinite(stamp) or any(values[n].shape != shape or not np.isfinite(values[n]).all()
                                         for n, shape in shapes.items())):
            raise ValueError('Finite IMU/encoder packet required')
        dt = 0. if self.previous_time is None else stamp - self.previous_time
        if self.previous_time is not None and not 0 < dt <= .02:
            raise ValueError('Monotonic sensor time with interval <=20ms required')
        gyro, accel = values['gyro'], values['accel']
        if dt:
            self.rotation = self.rotation * Rotation.from_rotvec((self.previous_gyro + gyro) * (.5 * dt))
            if (np.max(np.abs(values['wheel_speed'])) < .1
                    and np.max(np.abs(values['joint_velocity'])) < .1
                    and abs(np.linalg.norm(accel) - 9.81) < .3):
                measured_up = self.rotation.apply(accel / np.linalg.norm(accel))
                correction = np.cross(measured_up, [0, 0, 1])
                self.rotation = Rotation.from_rotvec(correction * dt / .5) * self.rotation
        angular_acceleration = (gyro - self.previous_gyro) / dt if dt else np.zeros(3)
        imu_offset = np.array([.075, 0, 0])
        lever_acceleration = (np.cross(angular_acceleration, imu_offset)
                              + np.cross(gyro, np.cross(gyro, imu_offset)))
        acceleration_world = self.rotation.apply(accel - lever_acceleration) - [0, 0, 9.81]
        if self.previous_acceleration is not None:
            self.velocity_world += .5 * (self.previous_acceleration + acceleration_world) * dt
        candidates, heights = [], []
        for side, sign in enumerate((-1, 1)):
            leg, velocity, parent_rate, _ = leg_kinematics(values['joint_position'][side],
                                                          values['joint_velocity'][side])
            # leg_kinematics is relative to hip midpoint, body origin is alpha hip.
            centre_body = np.array([leg[0] + sim.L5 / 2, sign * hw.TRACK_WIDTH / 2, leg[1]])
            relative = self.rotation.apply(np.cross(gyro, centre_body) + [velocity[0], 0, velocity[1]])
            wheel_omega = self.rotation.apply(gyro + [0, parent_rate + values['wheel_speed'][side], 0])
            axle_velocity = hw.WHEEL_RADIUS * np.cross(wheel_omega, [0, 0, 1])
            candidate = axle_velocity - relative
            # Same physical innovation/leg-rate scale as the retained shadow estimator.
            if (self.previous_time is None or (
                    np.linalg.norm(candidate - self.velocity_world) < .2
                    and np.max(np.abs(values['joint_velocity'][side])) <= 1.
                    and np.linalg.norm(acceleration_world) < 3.
                    and np.linalg.norm(accel) > 7.)):
                candidates.append(candidate)
            heights.append(hw.WHEEL_RADIUS - self.rotation.apply(centre_body)[2])
        if candidates:
            weight = 1. if self.previous_time is None else 1 - np.exp(-dt / .03)
            self.velocity_world += weight * (np.mean(candidates, axis=0) - self.velocity_world)
        velocity_world = self.velocity_world.copy()
        self.position_xy += .5 * (self.previous_velocity[:2] + velocity_world[:2]) * dt
        self.previous_time, self.previous_gyro = stamp, gyro.copy()
        self.previous_velocity = velocity_world.copy()
        self.previous_acceleration = acceleration_world.copy()
        position = np.r_[self.position_xy, np.mean(heights)]
        transform = np.eye(4)
        transform[:3, :3] = self.rotation.as_matrix()
        transform[:3, 3] = position
        quaternion = self.rotation.as_quat()[[3, 0, 1, 2]]
        return dict(**values, time_s=stamp, position_world=position,
                    velocity_world=velocity_world, quaternion_wxyz=quaternion,
                    pose_world=transform, rolling_update=bool(candidates),
                    support_assumption='flat_double_support')


class DriveFeedback:
    """Explicit sensor-derived view of the fields the legacy DRIVE controller consumes.

    Unmeasured passive state/sensors are NaN, not secretly copied from the simulator.
    Contact entries encode the declared flat-support prior, not measured contacts.
    Never pass this view to mj_forward/mj_step or use it for jumping.
    """
    def __init__(self, model, estimate):
        if estimate['support_assumption'] != 'flat_double_support':
            raise ValueError('Only the declared flat-support domain is implemented')
        self.qpos = np.full(model.nq, np.nan)
        self.qvel = np.full(model.nv, np.nan)
        self.qpos[:3] = estimate['position_world']
        self.qpos[3:7] = estimate['quaternion_wxyz']
        self.qvel[:3] = estimate['velocity_world']
        self.qvel[3:6] = estimate['gyro']
        for side, names in enumerate(JOINTS):
            for i, name in enumerate(names):
                joint = model.joint(name).id
                self.qpos[model.jnt_qposadr[joint]] = estimate['joint_position'][side, i]
                self.qvel[model.jnt_dofadr[joint]] = estimate['joint_velocity'][side, i]
        for i, name in enumerate(('wheel1', 'wheel2')):
            joint = model.joint(name).id
            self.qpos[model.jnt_qposadr[joint]] = estimate['wheel_angle'][i]
            self.qvel[model.jnt_dofadr[joint]] = estimate['wheel_speed'][i]
        self.sensordata = np.full(model.nsensordata, np.nan)
        self._sensors = dict(body_gyro=estimate['gyro'], body_accel=estimate['accel'])
        for name, value in self._sensors.items():
            start = model.sensor(name).adr[0]
            self.sensordata[start:start + 3] = value
        floor = model.geom('floor').id
        self.contact = tuple(SimpleNamespace(geom1=model.geom(name).id, geom2=floor)
                             for name in ('wheel_collide_L', 'wheel_collide_R'))
        self.ncon = len(self.contact)
        self.ctrl = np.zeros(model.nu)

    def sensor(self, name):
        return SimpleNamespace(data=self._sensors[name])


def drive_control(model, estimate, state):
    if (state.jp != 'DRIVE' or state.cmd_jump or state.cmd_jump_prepare or state.jp_pending):
        raise ValueError('Sensor DRIVE adapter cannot execute jump/landing or pending skills')
    view = DriveFeedback(model, estimate)
    sim.control(model, view, state)
    return view.ctrl.copy()
