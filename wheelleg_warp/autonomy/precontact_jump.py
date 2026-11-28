"""Oracle pre-contact wheel-velocity matching, with the original landing controller.

Flat landing height is a declared fixture prior. True base velocity/pose and the
original contact-driven phase are used here; this is not a deployable estimator.
"""
import math

import mujoco
import numpy as np

from wheelleg_warp.autonomy import step_skill, wheel_geometry
from state_estimation import leg_kinematics
import wheelleg_sim as sim


class LandingAxisOutOfRange(ValueError):
    """The observed leg is outside the vertical landing controller's usable range."""


def radial_rate_for_approach(base_vz, omega_world, rotation, leg, side, approach):
    """Kinematic target: hold leg angle while lowering the wheel at approach m/s."""
    length = np.linalg.norm(leg)
    radial_world = rotation@np.array([leg[0]/length, 0., leg[1]/length])
    offset = rotation@np.array([sim.L5/2+leg[0], (-1. if side == 'L' else 1.)*sim.hw.TRACK_WIDTH/2, leg[1]])
    coefficient = float(radial_world[2])
    if abs(coefficient) < .5:
        raise LandingAxisOutOfRange('Leg axis too far from vertical for this development controller')
    carrier_vz = float(base_vz+np.cross(omega_world, offset)[2])
    return float(np.clip((-approach-carrier_vz)/coefficient, -3., 3.))


class PrecontactJump:
    def __init__(self, approach_speed, *, enabled=True):
        if not math.isfinite(approach_speed) or not .1 <= approach_speed <= 1.5:
            raise ValueError('Declared development approach speed must be in [.1,1.5]m/s')
        self.approach_speed = float(approach_speed)
        self.enabled = bool(enabled)
        self.reference = None
        self.active = False
        self.diagnostic = {}

    def __call__(self, model, data, state):
        sim.control(model, data, state, residual=self)

    def measurements(self, model, data, ground):
        """Oracle default; sensor subclass replaces this whole measurement boundary."""
        wheels = [model.geom('wheel_collide_'+s).id for s in ('L', 'R')]
        clear = np.array([wheel_geometry.lower_height(model, data, g) for g in wheels])
        velocities = []
        for g in wheels:
            jp = np.zeros((3, model.nv)); jr = np.zeros_like(jp)
            mujoco.mj_jacGeom(model, data, jp, jr, g)
            velocities.append(float(jp[2]@data.qvel))
        rotation = np.empty(9); mujoco.mju_quat2Mat(rotation, data.qpos[3:7]); rotation = rotation.reshape(3, 3)
        return dict(clear=clear, velocities=np.array(velocities), rotation=rotation,
                    omega_world=rotation@data.sensor('body_gyro').data,base_vz=float(data.qvel[2]))

    def apply(self, model, data, state, low, high, *, base_infeasible=False):
        self.base = data.ctrl.copy(); self.executed = np.zeros(model.nu)
        ground = state.lqr6
        if ground is None:
            raise ValueError('An explicit six-state classical design is required')
        measurement=self.measurements(model,data,ground)
        clear=measurement['clear'];velocities=measurement['velocities']
        self.diagnostic = dict(active=False, wheel_clearance=clear, wheel_center_vz=np.array(velocities),
            radial_rate_request=np.zeros(2), reference_rate=np.zeros((2, 2)),
            reference=np.zeros((2, 2)) if self.reference is None else self.reference.copy(),
            reference_leg_length=np.zeros(2), invalid_reference=False, lower_bound=False,
            capturing_reference=np.zeros(2,dtype=bool),reference_envelope_excess_m=np.zeros(2))
        if state.jp != 'FLY' or not self.enabled:
            self.active = False; self.reference = None
            return
        # 80mm at the previous ~2.5m/s approach leaves ~32ms for actuator response.
        if not self.active and 0. < clear.min() <= .08 and max(velocities) < -.5:
            self.active = True
            self.reference = data.qpos[ground.qadr].copy()
        if not self.active:
            return
        self.advance_reference(model,data,state,measurement,np.ones(2,dtype=bool))
        state.L_cur = float(np.mean(self.diagnostic['reference_leg_length']))

    def advance_reference(self,model,data,state,measurement,mask):
        """Advance only selected legs; caller owns phase and global height reference."""
        mask=np.asarray(mask)
        if mask.shape!=(2,) or mask.dtype!=np.bool_ or self.reference is None:
            raise ValueError('An initialized reference and two boolean leg selections required')
        ground=state.lqr6
        rotation=measurement['rotation'];omega_world=measurement['omega_world']
        q, dq = data.qpos[ground.qadr], data.qvel[ground.vadr]
        next_reference = self.reference.copy(); requested_rate = []; bounded = False; invalid = False
        capturing=np.zeros(2,dtype=bool)
        approach=measurement.get('approach_speeds', (self.approach_speed,self.approach_speed))
        for i, side in enumerate(('L', 'R')):
            if not mask[i]:
                requested_rate.append(0.)
                continue
            leg = leg_kinematics(q[i], dq[i])[0]
            radial_rate = radial_rate_for_approach(measurement['base_vz'], omega_world, rotation, leg, side, approach[i])
            requested_rate.append(radial_rate)
            prior_length = sim.fk_joints(*self.reference[i])['leg_len']
            desired_length = float(np.clip(prior_length+radial_rate*model.opt.timestep, .16, .38))
            bounded |= desired_length <= .16+1e-10
            target = step_skill.checked_ik(model, side, [0., -desired_length])
            trial = self.reference[i]+np.clip(target-self.reference[i], -12.*model.opt.timestep, 12.*model.opt.timestep)
            fk = sim.fk_joints(*trial)
            try:
                checked = step_skill.checked_ik(model, side, [fk['xC']-sim.L5/2, fk['zC']])
                prior_excess=max(.16-prior_length,prior_length-.38,0.)
                next_excess=max(.16-fk['leg_len'],fk['leg_len']-.38,0.)
                capturing[i]=prior_excess>1e-9
                # Measured activation poses can be outside the command box.
                # Keep the original slew limit and permit only inward capture;
                # requiring entry in a single tick otherwise freezes the reference.
                capture_progress=capturing[i] and next_excess<prior_excess-1e-12
                if (next_excess>1e-9 and not capture_progress) or np.max(abs(checked-trial)) > 1e-6:
                    raise ValueError('Clipped reference left the declared branch/workspace')
            except ValueError:
                invalid = True
            else:
                next_reference[i] = trial
        rate = (next_reference-self.reference)/model.opt.timestep
        self.reference = next_reference
        commands=80.*(self.reference-q)+3.*(rate-dq)
        data.ctrl[ground.hip_actuators[mask]] = commands[mask]
        lengths = np.array([sim.fk_joints(*v)['leg_len'] for v in self.reference])
        self.diagnostic.update(active=True, radial_rate_request=np.array(requested_rate), reference_rate=rate,
            reference=self.reference.copy(), reference_leg_length=lengths, invalid_reference=invalid, lower_bound=bounded,
            capturing_reference=capturing,reference_envelope_excess_m=np.maximum(np.maximum(.16-lengths,lengths-.38),0.))
        self.executed = data.ctrl-self.base
        # sim.control owns the original final clipping and one motor-peak-time commit.
