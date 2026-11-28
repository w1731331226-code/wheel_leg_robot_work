"""Classic late-leg approach during LAND; no private force or learned action."""
import math
import numpy as np
import wheelleg_sim as sim
from wheelleg_warp.autonomy.tyre_design import RADIUS


class PerLegLanding:
    # Two controller ticks at the present0.5ms step. Development continuity
    # interval only, not an identified actuator response time.
    join_s=.001

    def __init__(self):self.reset()

    def reset(self):
        self.started=False;self.completed=False;self.pending=np.zeros(2,dtype=bool)
        self.join_start=np.full(2,np.nan);self.join_origin=np.zeros((2,2))
        self.join_wheel_origin=np.zeros(2)
        self.last_stamp=None;self.diagnostic={}

    def apply(self,controller,model,data,state):
        contact=np.asarray(controller.contact_estimate['contact'])
        stamp=float(state.boot_t)
        if (contact.shape!=(2,) or contact.dtype!=np.bool_ or not math.isfinite(stamp)
            or (self.last_stamp is not None and stamp<=self.last_stamp)):
            raise ValueError('Causal public per-leg contact and increasing controller time required')
        self.last_stamp=stamp
        ground=state.lqr6;base=data.ctrl.copy();height=state.L_cur
        if not self.started:
            if not contact.any():raise ValueError('LAND entry needs at least one public contact')
            if controller.reference is None:
                # Short hops can touch down before the descent-speed trigger arms the approach.
                controller.reference = data.qpos[ground.qadr].copy()
            self.pending=~contact.copy();self.started=True
        air=self.pending&~contact&np.isnan(self.join_start)
        joining=self.pending&contact&np.isnan(self.join_start)
        if joining.any():
            last=np.asarray(controller.last_executed_control)
            if last.shape!=(model.nu,) or not np.isfinite(last).all():
                raise ValueError('Previous finally limited motor command required for handoff')
            self.join_origin[joining]=last[ground.hip_actuators[joining]]
            self.join_wheel_origin[joining]=last[ground.wheel_actuators][joining]
            self.join_start[joining]=stamp
        # Once a delayed leg joins, do not restart its reference on contact flicker.
        measurement=controller.measurements(model,data,ground)
        controller.base=base;controller.executed=np.zeros(model.nu)
        controller.advance_reference(model,data,state,measurement,air)
        controller.diagnostic.update(wheel_clearance=measurement['clear'].copy(),
            wheel_center_vz=np.asarray(measurement['velocities']).copy())
        weight=np.ones(2)
        weight[air]=0.
        for side in np.flatnonzero(self.pending&np.isfinite(self.join_start)):
            w=float(np.clip((stamp-self.join_start[side])/self.join_s,0.,1.));weight[side]=w
            indices=ground.hip_actuators[side]
            data.ctrl[indices]=(1.-w)*self.join_origin[side]+w*base[indices]
            if w>=1.-1e-9:self.pending[side]=False
        self.apply_wheels(controller, model, data, ground, base, air, weight)
        self.completed=not self.pending.any()
        controller.active=not self.completed
        controller.executed=data.ctrl-base
        controller.diagnostic['active']=bool(air.any())
        assert state.L_cur==height
        self.diagnostic=dict(started=True,completed=self.completed,public_contact=contact.copy(),
            air_leg_mask=air.copy(),ground_weight=weight,join_start_s=self.join_start.copy(),
            ground_wheel_request_Nm=base[ground.wheel_actuators].copy(),
            retained_first_contact_ground_output=True,global_height_reference_unchanged=True)

    def apply_wheels(self, controller, model, data, ground, base, air, weight, *, forward=None):
        wheels = np.asarray(ground.wheel_actuators)
        joining = (~air) & (weight < 1.)
        data.ctrl[wheels[joining]] = ((1.-weight[joining])*self.join_wheel_origin[joining]
                                      + weight[joining]*base[wheels[joining]])
        if not air.any():
            return
        e = controller.estimate
        _, _, _, rolling, _ = controller.observer.wheel_state(e, e['position_world'], e['velocity_world'])
        frame = getattr(controller, 'skill_frame', None)
        if forward is None and frame is None:
            yaw = math.atan2(e['pose_world'][1, 0], e['pose_world'][0, 0])
            forward = np.array([math.cos(yaw), math.sin(yaw)])
        elif forward is None:
            forward = frame.forward_xy
        rates = e['wheel_speed'][air]
        match = rates + (e['velocity_world'][:2]-rolling[air, :2]) @ forward / RADIUS
        dofs = model.jnt_dofadr[model.actuator_trnid[wheels[air], 0]]
        data.ctrl[wheels[air]] = model.dof_damping[dofs]*rates + sim.wheel_speed_match_torque(rates, match)
