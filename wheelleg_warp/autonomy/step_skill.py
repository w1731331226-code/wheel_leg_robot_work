"""Finite unilateral lift/advance prototype over the shared classical controller.

The original sagittal feedback is retained as a starting point, not assumed valid
under single-wheel support. This prototype is evaluated with oracle feedback.
"""
import math

import numpy as np

from wheelleg_warp.autonomy import world
from state_estimation import leg_kinematics
import wheelleg_sim as sim


def smooth(value):
    u = float(np.clip(value, 0., 1.))
    return u*u*u*(10.+u*(-15.+6.*u))


def wheel_target(origin, progress, distance=.16, lift=.04):
    u = float(np.clip(progress, 0., 1.))
    return np.asarray(origin)+[distance*smooth(u), lift*16*u*u*(1-u)*(1-u)]


def checked_ik(model, side, target):
    target = np.asarray(target, dtype=float)
    if target.shape != (2,) or not np.isfinite(target).all() or target[1] >= 0:
        raise ValueError('Wheel target must be a finite x/z point below the hip')
    angles = np.asarray(sim.ik(-target[1], target[0]))
    fk = sim.fk_joints(*angles)
    actual = np.array([fk['xC']-sim.L5/2, fk['zC']])
    b = sim.L1*np.array([math.cos(sim.PHI1_STAND-angles[0]), math.sin(sim.PHI1_STAND-angles[0])])
    d = np.array([sim.L5, 0.])+sim.L4*np.array([math.cos(sim.PHI4_STAND-angles[1]), math.sin(sim.PHI4_STAND-angles[1])])
    c = target+np.array([sim.L5/2, 0.])
    avec = model.body_pos[model.body('wheel'+side).id][[0, 2]]
    cvec = model.site_pos[model.site('couplerB_'+side+'_end').id][[0, 2]]
    passive = [math.atan2(avec[1], avec[0])-math.atan2(*(c-b)[::-1])-angles[0],
               math.atan2(cvec[1], cvec[0])-math.atan2(*(c-d)[::-1])-angles[1]]
    joints = [model.joint(name).id for name in ('alpha'+side, 'beta'+side, 'passA_'+side, 'passC_'+side)]
    full = np.r_[angles, passive]
    if np.linalg.norm(actual-target) > 1e-8 or np.any(full < model.jnt_range[joints, 0]) or np.any(full > model.jnt_range[joints, 1]):
        raise ValueError('Target fails actual standing-branch FK or joint limits')
    return angles


class StepPrototype:
    def __init__(self, model, state, side, duration, start_s=1.5):
        if side not in ('L', 'R') or not math.isfinite(duration) or not .20 <= duration <= .50:
            raise ValueError('Expected side L/R and a 0.20–0.50s swing')
        if not math.isfinite(start_s) or start_s < 0 or state.lqr6 is None:
            raise ValueError('A start time and the classical six-state controller are required')
        self.ground = state.lqr6
        self.mass_scale = self.ground.mass_scale
        self.side, self.index = side, ('L', 'R').index(side)
        self.duration, self.start_s = float(duration), float(start_s)
        self.preload_s, self.settle_s = .30, .15
        self.lean_reference = .12
        self.origin = self.previous_reference = None
        self.phase = 'WAIT'
        self.requested_target = np.full(2, np.nan)
        state.lqr6 = self

    def trajectory_target(self, model, data, progress):
        return wheel_target(self.origin, progress)

    def apply(self, model, data, state):
        self.ground.apply(model, data, state)
        elapsed = float(data.time)-self.start_s
        if elapsed < 0:
            self.phase = 'WAIT'
            return
        if elapsed >= self.preload_s+self.duration+self.settle_s:
            self.phase = 'RECOVER'
            return
        if state.jp != 'DRIVE':
            raise RuntimeError('Step prototype cannot run during a jump')
        q, dq = data.qpos[self.ground.qadr], data.qvel[self.ground.vadr]
        legs = [leg_kinematics(q[i], dq[i]) for i in range(2)]
        virtual = np.array([np.linalg.solve(legs[i][3], data.ctrl[self.ground.hip_actuators[i]]) for i in range(2)])
        roll, _, _ = sim.euler(data)
        lean = (-1 if self.side == 'L' else 1)*self.lean_reference
        lean *= smooth(elapsed/self.preload_s)
        offset = np.clip(sim.KP_R*(roll-lean)+sim.KD_R*state.rw_f, -.035, .035)
        old_offset = np.clip(sim.KP_R*roll+sim.KD_R*state.rw_f, -.035, .035)
        virtual[:, 0] += self.mass_scale*sim.KP_LEG*(offset-old_offset)*np.array([1., -1.])
        if elapsed < self.preload_s:
            self.phase = 'PRELOAD'
            for i in range(2):
                data.ctrl[self.ground.hip_actuators[i]] = legs[i][3]@virtual[i]
            return
        u = min(1., (elapsed-self.preload_s)/self.duration)
        self.phase = 'SWING' if u < 1 else 'SETTLE'
        if self.origin is None:
            self.origin = legs[self.index][0].copy()
            self.previous_reference = q[self.index].copy()
        self.requested_target = self.trajectory_target(model, data, u)
        reference = checked_ik(model, self.side, self.requested_target)
        reference_rate = (reference-self.previous_reference)/model.opt.timestep
        self.previous_reference = reference
        servo = 80.*(reference-q[self.index])+3.*(reference_rate-dq[self.index])
        blend = smooth(u/.15)
        support = 1-self.index
        # Transfer the requested radial support, without inventing a measured contact.
        virtual[support, 0] += blend*max(0., virtual[self.index, 0])
        for i in range(2):
            data.ctrl[self.ground.hip_actuators[i]] = legs[i][3]@virtual[i]
        ids = self.ground.hip_actuators[self.index]
        data.ctrl[ids] = (1-blend)*data.ctrl[ids]+blend*servo
        # sim.control performs its original final torque/speed envelope after apply().
