"""Side-specific vertical support estimate for the ideal torque actuators on the official field."""
import numpy as np
from state_estimation import leg_kinematics, vertical_wheel_support
from wheelleg_warp.autonomy.world import hw


class WaveSupport:
    def __init__(self, model):
        dofs = model.jnt_dofadr[[model.joint(n+s).id for s in 'LR' for n in ('alpha','beta')]].reshape(2, 2)
        self.armature = model.dof_armature[dofs].copy()
        self.damping = model.dof_damping[dofs].copy()
        self.low_load_N = .08 * .5 * model.body_mass.sum() * abs(model.opt.gravity[2])
        self.dt = model.opt.timestep
        self.previous_time = None
        self.previous_low = np.zeros(2, bool)

    def update(self, estimate, prior_hip_torque):
        stamp = estimate['time_s']
        rotation = estimate['pose_world'][:3,:3]
        rates = estimate['joint_velocity']
        legs = [leg_kinematics(q, dq) for q, dq in zip(estimate['joint_position'], rates)]
        relative_vz = np.empty(2)
        for side, (leg, dc, _, _) in enumerate(legs):
            arm = np.array([leg[0], (side-.5)*hw.TRACK_WIDTH, leg[1]])
            relative_vz[side] = rotation[2] @ (np.cross(estimate['gyro'], arm) + [dc[0], 0., dc[1]])
        force = np.full(2, np.nan)
        unloaded = None
        if self.previous_time is not None and abs(stamp-self.previous_time-self.dt) < 1e-8:
            transmitted = prior_hip_torque - self.armature*(rates-self.previous_rates)/self.dt - self.damping*rates
            axle_specific_z = rotation[2] @ estimate['accel'] + (relative_vz-self.previous_vz)/self.dt
            for side, (leg, _, _, jac) in enumerate(legs):
                force[side] = vertical_wheel_support(leg, jac, transmitted[side], rotation[2,[0,2]],
                    axle_specific_z[side], hw.WHEEL_ASSEMBLY_MASS + hw.STATOR_MASS)
            low = force < self.low_load_N
            unloaded = low & self.previous_low
            self.previous_low = low
        else:
            self.previous_low[:] = False
        self.previous_time, self.previous_rates, self.previous_vz = stamp, rates.copy(), relative_vz
        return force, unloaded
