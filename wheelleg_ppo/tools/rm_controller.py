"""RoboMaster 思路的本机六状态 LQR + VMC 名义仿真候选。

只保留六个 LQR 反馈状态；腿长/腿速由独立 VMC 支撑环处理。
从本机模型求增益，不复制开源机器人质量、符号或增益常数。
"""
import math
from functools import lru_cache

import mujoco
import numpy as np

import model_lqr as ml
import wheelleg_sim as sim
from state_estimation import leg_kinematics


def design_controller(model, heights=None):
    """显式离线设计；随机物理模型不得隐式调用此函数。"""
    heights = np.array([sim.L_SQUAT_MIN, sim.L_PREP, sim.L_STAND, sim.L_MAX]
                       if heights is None else heights, dtype=float)
    if len(heights) < 2 or not np.isfinite(heights).all() or heights[0] < .115 or heights[-1] > sim.L_MAX or np.any(np.diff(heights) <= 0):
        raise ValueError('名义腿高设计节点无效')
    table = []
    inputs = ml.sagittal_basis(model)[1]
    for height in heights:
        ref, a, b, _ = ml.design(model, height, min_height=float(heights[0]))
        gain, report = ml.reduced_design(model, ref, a, b, 6)
        if not report['linear_pass']:
            raise RuntimeError('六状态候选的频响/省略动态/完整闭环未通过')
        c, g, _ = ml.vmc_coordinates(ref)
        # 取出两路六状态反馈，第三路固定为独立的腿长 PD。
        k6 = (np.linalg.solve(g, gain)[:2] @ np.linalg.pinv(c[:6]))
        equilibrium_input = np.linalg.solve(g, np.linalg.pinv(inputs) @ ref.ctrl)
        fk = sim.fk_joints(ref.qpos[7], ref.qpos[10])
        k6.setflags(write=False)
        equilibrium_input.setflags(write=False)
        table.append((k6, equilibrium_input, fk['phi5'] + math.pi / 2))
    heights.setflags(write=False)
    return heights, tuple(table), float(sum(model.body_mass) / sim.hw.BASELINE_MASS), float(model.opt.timestep)


@lru_cache(maxsize=1)
def nominal_design():
    """每进程一次：固定名义模型的增益、前馈、平衡角和质量缩放。"""
    model, _ = sim.load_model(ml.XML, True)
    return design_controller(model)


@lru_cache(maxsize=1)
def nominal_design_115():
    """height-115独立五节点设计；保留旧名义四节点不变。"""
    model, _ = sim.load_model(ml.XML, True)
    return design_controller(model, (.115, sim.L_SQUAT_MIN, sim.L_PREP, sim.L_STAND, sim.L_MAX))


def posture_velocity_reference(posture):
    """Optional commanded rates; measured velocity and old static paths stay intact."""
    provider = getattr(posture, 'velocity_reference', None)
    if provider is None:
        return np.zeros(2), 0.0
    if not callable(provider):
        raise ValueError('Posture velocity reference must be callable')
    try:
        lengths, roll = provider()
        lengths, roll = np.asarray(lengths, dtype=float), np.asarray(roll)
        if (lengths.shape != (2,) or roll.ndim != 0 or roll.dtype.kind not in 'fiu'
                or not np.isfinite(lengths).all() or not np.isfinite(roll)):
            raise ValueError('Finite two leg rates and scalar roll rate required')
        return lengths.copy(), float(roll)
    except (TypeError, ValueError) as error:
        raise ValueError('Invalid posture velocity reference') from error


class SixStateController:
    def __init__(self, model, design=None):
        self.heights, self.table, self.mass_scale, timestep = nominal_design() if design is None else design
        if not math.isclose(model.opt.timestep, timestep, rel_tol=0, abs_tol=1e-12):
            raise ValueError('物理步长与冻结控制器采样周期不一致')
        self.joints = np.array([[model.joint(n).id for n in names] for names in
                                [('alphaL', 'betaL'), ('alphaR', 'betaR')]])
        self.qadr, self.vadr = model.jnt_qposadr[self.joints], model.jnt_dofadr[self.joints]
        self.hip_actuators = np.array([[model.actuator(n).id for n in names] for names in
                                      [('motor_alphaL', 'motor_betaL'), ('motor_alphaR', 'motor_betaR')]])
        self.wheel_actuators = [model.actuator(n).id for n in ('motor_wheelL', 'motor_wheelR')]
        self.stop_xy = None

    def design_at_length(self, length):
        index = int(np.clip(np.searchsorted(self.heights, length) - 1, 0, len(self.heights) - 2))
        ratio = float(np.clip((length - self.heights[index]) /
                              (self.heights[index + 1] - self.heights[index]), 0, 1))
        return [(1 - ratio)*a + ratio*b for a, b in zip(self.table[index], self.table[index+1])]

    def apply(self, model, data, state):
        """在原状态机完成计算后替换地面共模，保留其 roll/yaw 差模和跳跃控制。"""
        if state.jp not in ('DRIVE', 'LAND'):
            self.stop_xy = None
            return
        posture = getattr(state, 'ground_posture', None)
        target_rates, target_roll_rate = posture_velocity_reference(posture)
        moving_reference = bool(np.any(target_rates) or target_roll_rate != 0.)
        if moving_reference and state.jp != 'DRIVE':
            raise ValueError('Moving posture rates require explicit ground DRIVE')
        q, dq = data.qpos[self.qadr], data.qvel[self.vadr]
        legs = [leg_kinematics(q[i], dq[i]) for i in range(2)]
        lengths = np.array([np.linalg.norm(leg[0]) for leg in legs])
        rates = np.array([leg[3][:, 0] @ dq[i] for i, leg in enumerate(legs)])
        angle_rates = np.array([leg[3][:, 1] @ dq[i] for i, leg in enumerate(legs)])
        length = float(np.mean(lengths))
        gain, feedforward, theta_eq = self.design_at_length(length)
        roll, pitch, yaw = sim.euler(data)
        pitch_rate = float(data.sensor('body_gyro').data[1])
        theta = np.mean([math.atan2(leg[0][1], leg[0][0]) for leg in legs]) + math.pi / 2 - pitch
        velocity = sim.forward_component(data.qvel, yaw)  # 名义真值；影子估计待实测回标。
        if abs(state.cmd_vel) > 0.01 or abs(velocity) > 0.03:
            self.stop_xy = None
        elif self.stop_xy is None:
            self.stop_xy = data.qpos[:2].copy()
        position_error = (0.0 if self.stop_xy is None else
                          sim.forward_component(data.qpos[:2] - self.stop_xy, yaw))
        if state.jp == 'DRIVE' and getattr(state, 'rolling_uneven_surface', False):
            position_error -= getattr(state, 'wave_climb_lead_m', 0.)
        grade_torque = getattr(state, 'fly_ramp_drive_torque', 0.) if state.jp == 'DRIVE' else 0.
        if grade_torque:
            # A sustained ramp shifts equilibrium; a short wave only changes wheel drive.
            weight = self.mass_scale * sim.hw.BASELINE_MASS * abs(model.opt.gravity[2])
            theta_eq -= math.asin(np.clip(2.*grade_torque/(weight*length), -1., 1.))
        state6 = np.array([theta - theta_eq, np.mean(angle_rates) - pitch_rate,
                           position_error, velocity - state.cmd_vel, pitch, pitch_rate])
        wheel, hub = feedforward[:2] - gain @ state6
        wheel += grade_torque
        if state.jp == 'DRIVE':
            wheel += getattr(state, 'wave_drive_torque', 0.)
        roll_error = roll if posture is None else roll-posture.roll_rad
        targets = state.L_cur if posture is None else posture.lengths_m
        roll_rate_error = state.rw_f-target_roll_rate if moving_reference else state.rw_f
        radial_rate_error = rates-target_rates if moving_reference else rates
        offset = np.clip(sim.KP_R * roll_error + sim.KD_R * roll_rate_error, -0.035, 0.035)
        force = feedforward[2] + self.mass_scale * (
            sim.KP_LEG * (targets + np.array([offset, -offset]) - lengths)
            - sim.KD_LEG * radial_rate_error)
        height_reference = getattr(state, 'wave_height_reference', None)
        if height_reference is not None:
            mapped, heights, vertical_rates, vertical_axis, gyro = height_reference
            for side in np.flatnonzero(mapped):
                point, speed, _, _ = legs[side]
                arm = np.array([point[0], 0., point[1]])
                height = -(vertical_axis @ arm)
                height_rate = -(vertical_axis @ (np.cross(gyro, arm) + [speed[0], 0., speed[1]]))
                # Bound the impact transient; the spring and gravity terms still support the chassis.
                damper = np.clip(self.mass_scale*sim.KD_LEG*(vertical_rates[side]-height_rate),
                                 -feedforward[2], feedforward[2])
                roll_offset = offset if side == 0 else -offset
                force[side] = feedforward[2] + self.mass_scale*sim.KP_LEG*(heights[side]+roll_offset-height) + damper
        unloaded = getattr(state, 'wave_unloaded', None) if state.jp == 'DRIVE' else None
        if unloaded is None:
            virtual = np.array([np.linalg.solve(leg[3], data.ctrl[self.hip_actuators[i]])
                                for i, leg in enumerate(legs)])
            virtual[:, 1] += hub - virtual[:, 1].mean()
        else:
            # Shared chassis state, independent length scheduling and swing feedback.
            virtual = np.empty((2, 2))
            wheel = np.zeros(2)
            for side, leg in enumerate(legs):
                side_gain, side_feed, side_eq = self.design_at_length(lengths[side])
                angle = math.atan2(leg[0][0], -leg[0][1])-pitch
                swing = np.array([angle, angle_rates[side]-pitch_rate])
                if unloaded[side]:
                    virtual[side, 1] = -side_gain[1,:2] @ swing
                else:
                    side_state = state6.copy()
                    side_state[:2] = swing - [side_eq, 0.]
                    wheel[side], virtual[side, 1] = side_feed[:2] - side_gain @ side_state
                    wheel[side] += state.wave_drive_torque
        virtual[:, 0] = force
        for i, leg in enumerate(legs):
            data.ctrl[self.hip_actuators[i]] = leg[3] @ virtual[i]
        # 旧 DRIVE 输出还混有低速轮阻尼及质量缩放；不能把它们当作纯航向差矩继承。
        if unloaded is None:
            wheel = [wheel + state.yaw_torque, wheel - state.yaw_torque]
        data.ctrl[self.wheel_actuators] = wheel
        data.ctrl[:] = np.clip(data.ctrl, model.actuator_ctrlrange[:, 0],
                               model.actuator_ctrlrange[:, 1])
