"""Sensor-only turn-rate PI over the unchanged common-mode VMC/LQR DRIVE path."""
from collections import deque
import math

import numpy as np
from wheelleg_warp.autonomy.world import hw
from wheelleg_warp.autonomy.tyre_design import RADIUS
from wheelleg_warp.autonomy.balance_support import WaveSupport


MOVING_TURN_MIN_RAD_S = .35
TURN_ACCEL_RAD_S2 = 4.


def slew_command(previous, target, rate, dt):
    step = rate*dt
    return previous + max(-step, min(step, target-previous))


def moving_turn_request(turn, heading_error, forward_speed, limit):
    if forward_speed <= 0. or turn == 0.:
        return turn
    floor = min(MOVING_TURN_MIN_RAD_S, limit)
    # Begin stopping within the angle swept while braking from the minimum rate.
    if abs(heading_error) <= floor**2/(2.*TURN_ACCEL_RAD_S2):
        return 0.
    return math.copysign(min(limit, max(abs(turn),floor)), turn)


def grade_torques(normals, heading_xy, weight):
    """Common drive and differential steering from the two mapped wheel grades."""
    grades = -(normals[:, :2] @ heading_xy) / normals[:, 2]
    left, right = grades / np.hypot(1., grades)
    scale = .25 * weight * RADIUS
    return scale*(left+right), scale*(left-right)


def wave_climb_assist(grade_torque, target_speed, axle_speeds, slip):
    # Fade out on overspeed or when either tyre stops rolling with its axle.
    deficit = max(0., target_speed-max(axle_speeds))
    grip = np.clip(1.-np.max(abs(slip))/.12, 0., 1.)
    return min(max(0., grade_torque)*.5, deficit, .45)*grip


def climb_progress_lead(previous, dt, target, axle_speed, supported_climb):
    # Track missed uphill distance with both wheel and hip LQR outputs. A quarter
    # of the 240 mm pitch bounds the lead; let it unwind on recovery or descent.
    rate = min(.35, target)-axle_speed if supported_climb else -.6
    return float(np.clip(previous+dt*rate, 0., .06))


# Retained for fixed-state comparisons against the recorded v18/v19 controllers.
def match_recontact_speed(command, slip):
    """Limit each overspeed wheel, blending from the drive request into speed damping."""
    excess = np.maximum(slip-.12, 0.)
    blend = np.minimum(excess/.12, 1.)
    braking = -np.minimum(3.*excess, hw.MOTOR_RATED_TORQUE)
    return command + blend*np.minimum(braking-command, 0.)


def isolated_overspeed_duration(slip, previous, dt):
    isolated = (slip > .24) & (np.abs(slip[::-1]) <= .12)
    return np.where(isolated, previous + dt, 0.)


def trim_valley_drive(state, estimate, centres, support, loaded, tread_error, command):
    stamp = estimate['time_s']
    if state.wave_valley is not None:
        lead, arrival, point, direction = state.wave_valley
        progress = (centres[lead, :2]-point) @ direction
        if progress >= .12 or stamp-arrival > .5:
            state.wave_valley = None
        elif stamp >= arrival and progress >= 0 and loaded[lead] and support['static_prior'].all():
            grades = -(support['normal'][:, :2] @ direction)/support['normal'][:, 2]
            slip = (tread_error[:, :2] @ direction + grades*tread_error[:, 2])/np.hypot(1., grades)
            if grades[lead] > 0 and slip[lead] > .24 and abs(slip[1-lead]) <= .12:
                # Take away excess positive drive only on the first tyre to strike.
                trim = min(max(command[lead], 0.), 3.*(slip[lead]-.12))
                command[lead] -= trim
                state.wave_valley_trim[lead] = trim


class ValleyExitDrive:
    """Match just the slipping, slower axle after both tyres meet the rising face."""
    def __init__(self, dt):
        self.samples = deque(maxlen=max(1, round(.025/dt)))
        self.descending = False
        self.entry = None
        self.past_crest = np.zeros(2, dtype=bool)

    def apply(self, direction, centres, speeds, support, loaded, tread_error, command, trim):
        if not support['static_prior'].all():
            self.samples.clear()
            return self.entry is not None
        normals = support['normal']
        grades = -(normals[:, :2] @ direction)/normals[:, 2]
        if (grades < -.1).all():
            self.descending = True
            self.entry = None
        if self.descending and (grades > .1).all():
            self.entry = centres[:, :2].copy()
            self.past_crest[:] = False
            self.samples.clear()
            self.descending = False
        if self.entry is None:
            return False

        # A wheel that rolls back into the valley has not passed its crest.
        advance = (centres[:, :2]-self.entry) @ direction
        self.past_crest |= (advance > .06) & (grades <= 0.)
        slip = (tread_error[:, :2] @ direction + grades*tread_error[:, 2])/np.hypot(1., grades)
        axle_speed = speeds[:, :2] @ direction
        self.samples.append((slip[0], slip[1], axle_speed[0]-axle_speed[1]))
        if len(self.samples) < self.samples.maxlen:
            return False  # Preserve the original impact response for one full estimate window.
        mean_left, mean_right, speed_delta = np.mean(self.samples, axis=0)
        side = 0 if speed_delta < 0. else 1
        mean_slip = (mean_left, mean_right)[side]
        if (not self.past_crest[side] and grades[side] > 0. and loaded[side]
                and abs(speed_delta) > .02 and mean_slip > .24 and slip[side] > .12):
            trim[side] = min(max(command[side], 0.), 3.*(min(mean_slip, slip[side])-.12))
            command[side] -= trim[side]
        return True


class SteeringDrive:
    def __init__(self,state):
        if state.lqr6 is None: raise ValueError('Six-state ground controller required')
        self.ground=state.lqr6;self.mass_scale=self.ground.mass_scale
        self.integral=0.;self.previous_request=0.;state.lqr6=self
        self.wave_heading_line = None
        self.wave_rate_request = np.nan

    def apply(self,model,data,state):
        request=float(state.cmd_turn)
        self.wave_rate_request = np.nan
        if self.wave_heading_line is not None and state.jp == 'DRIVE' and state.leg_coordination_enabled:
            axis, exit_station = self.wave_heading_line
            owner = self.frame_owner
            estimate = owner.estimate
            centres, *_ = owner.observer.wheel_state(estimate, estimate['position_world'], estimate['velocity_world'])
            if min(centres[:, :2] @ axis) >= exit_station:
                self.wave_heading_line = None
                self.integral = 0.
            else:
                forward = estimate['pose_world'][:2, 0]
                bearing = np.arctan2(forward[0]*axis[1]-forward[1]*axis[0], forward @ axis)
                # Close the heading loop on each IMU tick, including through a held navigation request.
                # Dedicated straight-line correction on the validated wave course.
                target = moving_turn_request(8.*bearing, bearing, state.cmd_vel, MOVING_TURN_MIN_RAD_S)
                target = float(np.clip(target, -MOVING_TURN_MIN_RAD_S, MOVING_TURN_MIN_RAD_S))
                request = slew_command(self.previous_request,target,TURN_ACCEL_RAD_S2,model.opt.timestep)
                self.wave_rate_request = request
        holding_heading = np.isfinite(self.wave_rate_request)
        if abs(request)>.01:
            self.ground.stop_xy=None  # Pure rotation moves the base origin about the wheel-axle midpoint.
        self.ground.apply(model,data,state)
        rough = getattr(state, 'rolling_uneven_surface', False) and state.jp == 'DRIVE'
        if abs(request)<=.01 and not rough and not holding_heading:
            self.integral=0.;self.previous_request=0.;return
        if not holding_heading and request*self.previous_request<0: self.integral=0.
        error=request-float(data.sensor('body_gyro').data[2])
        self.integral=float(np.clip(self.integral+error*model.opt.timestep,-.4,.4))
        # An alternating loaded wheel can rotate the chassis even on a straight
        # request. Give the gyro loop its rated torque range on that terrain.
        limit = hw.MOTOR_RATED_TORQUE if rough else .5
        yaw_torque=float(np.clip(.8*error+self.integral,-limit,limit))
        ids = self.ground.wheel_actuators
        if rough and getattr(state, 'wave_unloaded', None) is not None:
            data.ctrl[ids] += [yaw_torque, -yaw_torque]
        else:
            common = float(np.mean(data.ctrl[ids]))
            data.ctrl[ids] = [common+yaw_torque, common-yaw_torque]
        state.yaw_torque=yaw_torque;self.previous_request=request
        # sim.control retains the original final physical motor envelope.


class ProjectedSteering(SteeringDrive):
    """Existing frame-relative position hold over the same yaw PI controller."""
    def __init__(self, state):
        super().__init__(state)
        for name in ('heights', 'table', 'qadr', 'vadr', 'hip_actuators', 'wheel_actuators'):
            setattr(self, name, getattr(self.ground, name))
        self.hold_x = None
        self.wave_support = None
        self.valley_exit = None
        state.wave_valley = None
        state.wave_valley_trim = np.zeros(2)
        state.wave_route_direction = None
        state.wave_unloaded = None
        state.wave_vertical_support_N = np.full(2, np.nan)
        state.wave_drive_torque = 0.
        state.wave_climb_lead_m = 0.
        state.wave_climb_assist_Nm = 0.

    def apply(self, model, data, state):
        if self.hold_x is not None and state.jp == 'DRIVE':
            self.ground.stop_xy = self.frame_owner.skill_frame.point(self.hold_x)
        rough = getattr(state, 'rolling_uneven_surface', False) and state.jp == 'DRIVE'
        state.wave_drive_torque = steer_grade = 0.
        state.wave_climb_assist_Nm = 0.
        state.wave_unloaded = None
        state.wave_height_reference = None
        state.wave_vertical_support_N[:] = np.nan
        state.wave_valley_trim[:] = 0.
        if not rough:
            state.wave_climb_lead_m = 0.
            state.wave_valley = None
            self.valley_exit = None
        if rough:
            owner = self.frame_owner
            estimate = owner.estimate
            if self.wave_support is None:
                self.wave_support = WaveSupport(owner.observer.model)
            prior = getattr(owner, 'last_executed_control', None)
            if prior is not None:
                state.wave_vertical_support_N, state.wave_unloaded = self.wave_support.update(
                    estimate, prior[self.hip_actuators])
                if state.wave_unloaded is not None:
                    # A link propped on the road can transmit effort even when the tyre is clear.
                    contact = owner.contact_estimate
                    state.wave_unloaded |= ~contact['contact'] & contact['unload_evidence']
            head = estimate['pose_world'][:2,0]
            support = owner.observed_support
            if getattr(state, 'wave_course_control', False):
                centres, velocities, *_ = owner.observer.wheel_state(
                    estimate, estimate['position_world'], estimate['velocity_world'])
                axis, start, end = state.wave_road_span
                station = centres[:, :2] @ axis
                mapped = support['static_prior'] & (station >= start) & (station <= end)
                if mapped.any():
                    plane = support['plane']
                    grade = plane[:, :2]
                    axle_z = np.sum(grade*centres[:, :2], axis=1) + plane[:, 2] + RADIUS*np.sqrt(1.+np.sum(grade**2, axis=1))
                    height = np.clip(state.wave_hip_datum-axle_z, .15, .235)
                    height_rate = -np.sum(grade*velocities[:, :2], axis=1)
                    state.wave_height_reference = (mapped, height, height_rate, estimate['pose_world'][2,:3], estimate['gyro'])
            loaded = (~state.wave_unloaded if state.wave_unloaded is not None
                      else owner.contact_estimate['contact'])
            if support['static_prior'].all() and loaded.any():
                weight = owner.support_residual.mass * abs(model.opt.gravity[2])
                state.wave_drive_torque, steer_grade = grade_torques(
                    support['normal'], head/np.linalg.norm(head), weight)
        super().apply(model, data, state)
        if rough:
            geometry = owner.observer
            centres, speeds, _, rolling, _ = geometry.wheel_state(estimate, estimate['position_world'],
                                                        estimate['velocity_world'])
            tread_error = rolling-estimate['velocity_world']
            command = data.ctrl[self.wheel_actuators]
            if steer_grade:
                yaw = np.clip(state.yaw_torque+steer_grade, -hw.MOTOR_RATED_TORQUE, hw.MOTOR_RATED_TORQUE)
                delta = yaw-state.yaw_torque
                command += [delta, -delta]
                state.yaw_torque = yaw
            overspeed = np.maximum(tread_error[:,:2] @ head-.12, 0.)
            axle_speed = speeds[:,:2] @ head
            slip = tread_error[:,:2] @ head
            both_supported = loaded.all() and support['static_prior'].all()
            if both_supported:
                state.wave_climb_assist_Nm = wave_climb_assist(state.wave_drive_torque, state.cmd_vel, axle_speed, slip)
                command += state.wave_climb_assist_Nm
            state.wave_climb_lead_m = climb_progress_lead(
                state.wave_climb_lead_m, model.opt.timestep, state.cmd_vel, axle_speed.mean(),
                both_supported and state.wave_drive_torque > 0. and np.max(abs(slip)) < .12)
            if state.wave_unloaded is not None:
                if loaded.any():
                    command[loaded] -= min(max(0., float(command[loaded].mean())), 3.*overspeed[loaded].max())
                command[state.wave_unloaded] = 0.
            else:
                command -= min(max(0.,float(command.mean())), float(3.*overspeed.max()))
            if self.valley_exit is None:
                self.valley_exit = ValleyExitDrive(model.opt.timestep)
            after_impact = state.wave_route_direction is not None and self.valley_exit.apply(
                state.wave_route_direction, centres, speeds, support, loaded, tread_error, command, state.wave_valley_trim)
            if not after_impact:
                trim_valley_drive(state, estimate, centres, support, loaded, tread_error, command)
            data.ctrl[self.wheel_actuators] = command

