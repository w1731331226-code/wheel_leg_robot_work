"""Explicit ground-reference handoff to a fixed classic jump and back.

Development only: one continuous public observer/controller workspace, no learned
low-level action, no automatic admission to the high-level common skill library.
"""
import math
import numpy as np
from wheelleg_warp.autonomy.ground_skill_bridge import GroundSkillBridge, STATE_FIELDS
from wheelleg_warp.autonomy.sensor_jump_control import SensorJumpControl
from wheelleg_warp.autonomy.per_leg_landing import PerLegLanding
import wheelleg_sim as sim


class PreparedJumpExecutor(SensorJumpControl):
    contract='prepared_classic_jump_handoff_development_v0.1'

    def __init__(self,model,nominal,*,takeoff_momentum_guard=False,per_leg_landing=True):
        if type(takeoff_momentum_guard) is not bool:raise ValueError('Explicit development takeoff guard flag required')
        if type(per_leg_landing) is not bool:raise ValueError('Explicit development per-leg landing flag required')
        super().__init__(model,use_com_force=True,force_derivative_order=2,
                         immediate_model_unload=True,nominal_wheel_model=nominal)
        self.takeoff_momentum_guard=takeoff_momentum_guard
        self.thrust_diagnostic=dict(enabled=False,requested=False)
        self.per_leg_landing=per_leg_landing;self.landing_control=PerLegLanding()
        self.last_executed_control=None
        self._ground=GroundSkillBridge(development_postures=True)
        self.mode='GROUND';self.events=[];self.last_stamp=None;self.failure=None
        self._parked=None;self.started=None;self.profile=None;self.triggered=False
        self.land_time=None;self.seen_phases=set()

    @property
    def bridge(self):
        if self.mode!='GROUND':raise ValueError('Ground requests/observations are suspended during jump ownership')
        return self._ground

    def apply(self,model,data,state,low,high,*,base_infeasible=False):
        if self.per_leg_landing and state.jp=='LAND' and not self.landing_control.completed:
            if not np.isfinite(self.estimate['lidar_age_s']) or self.estimate['lidar_age_s']>.05:
                if not self.allows_propagated_height(self.estimate):
                    raise RuntimeError('Air-leg landing approach needs fresh reference-height support')
            self.landing_control.apply(self,model,data,state)
        else:
            super().apply(model,data,state,low,high,base_infeasible=base_infeasible)
            if state.jp!='LAND':self.landing_control.reset()

    def _request_clock(self,stamp):
        if not math.isfinite(stamp) or self.last_stamp is None or abs(stamp-self.last_stamp)>1e-8:
            raise ValueError('Jump request must follow current completed public feedback')

    def request_thrust_end(self,estimate,state,relative,relative_velocity,dt):
        enabled=bool(self.takeoff_momentum_guard and self.mode=='JUMP' and self.profile=='forward_nominal' and state.jp=='JUMP')
        self.thrust_diagnostic=dict(enabled=enabled,requested=False)
        if not enabled:return False
        if relative is None or relative_velocity is None:raise ValueError('Public nominal COM kinematics required')
        velocity=estimate['velocity_world']+estimate['pose_world'][:3,:3]@(
            np.cross(estimate['gyro'],relative)+relative_velocity)
        age=state.boot_t+dt-state.jp_t0;roll_rate=float(estimate['gyro'][0])
        if not np.isfinite(velocity).all() or not math.isfinite(age) or not math.isfinite(roll_rate):
            raise ValueError('Finite public momentum/gyro and software phase clock required')
        # Fixed candidate:2.4m/s is a nominal same-height ballistic planning
        # threshold,not a range/safety guarantee; .05rad/s is a trigger,not a bound.
        requested=bool(age>.02 and velocity[2]>=2.4 and abs(roll_rate)>=.05 and estimate['velocity_world'][2]>.20)
        self.thrust_diagnostic=dict(enabled=True,requested=requested,push_age_s=float(age),
            public_com_vz_m_s=float(velocity[2]),public_roll_rate_rad_s=roll_rate,
            contact_state_not_overridden=True,physical_flight_claim=False)
        return requested

    def jump_rejection_reason(self,state,profile,stamp):
        self._request_clock(stamp)
        if profile not in ('stationary_nominal','forward_nominal'):
            raise ValueError('Only the existing fixed classic jump templates are supported')
        reason=None
        if self.mode!='GROUND' or self.failure:reason='already_committed_or_failed'
        else:
            snap=self._ground.snapshot(stamp)
            ref=getattr(state,'ground_posture',None)
            if ref is not self._ground._reference:raise ValueError('Ground reference owner changed')
            p=self._ground._request['parameters']
            ready=(np.max(abs(snap['reference'][[0,1,3,4]]-.30))<=1e-7
                and np.array_equal(ref.lengths_m,[.30,.30]) and np.array_equal(ref.target_lengths_m,[.30,.30])
                and abs(snap['reference'][2])<=1e-7 and abs(snap['reference'][5])<=1e-7
                and bool(snap['state'][STATE_FIELDS.index('stationary_recovery_proxy')])
                and snap['public_contact'].all() and p.get('speed_m_s',0.)==0. and p.get('yaw_rate_rad_s',0.)==0.
                and state.jp=='DRIVE' and not state.jp_pending and not state.cmd_jump and not state.cmd_jump_prepare
                and state.jp_takeoff_z==0. and abs(state.L_cur-.30)<=1e-9)
            if not ready:reason='requires_recovered_symmetric30cm_ground_pose'
        return reason

    def request_jump(self,state,profile,stamp):
        reason=self.jump_rejection_reason(state,profile,stamp)
        event=dict(time_s=float(stamp),event='jump_requested',profile=profile,accepted=reason is None,reason=reason)
        self.events.append(event)
        if reason is not None:return event.copy()
        self._parked=state.ground_posture
        state.ground_posture=None
        self.mode='JUMP';self.started=float(stamp);self.profile=profile
        self.triggered=False;self.land_time=None;self.seen_phases=set()
        self.events.append(dict(time_s=float(stamp),event='ground_reference_released',reference_m=.30,
                                estimator_reset=False,physical_success_claim=False))
        return event.copy()

    def _check_parked(self,state):
        if (getattr(state,'ground_posture',None) is not None or self._parked is not self._ground._reference
            or not np.array_equal(self._parked.lengths_m,[.30,.30])
            or not np.array_equal(self._parked.target_lengths_m,[.30,.30])
            or self._parked.roll_rad!=0. or self._parked.target_roll_rad!=0.):
            raise ValueError('Suspended ground reference was changed or another owner was attached')

    @staticmethod
    def _current_pose_ready(estimate):
        lengths=np.array([sim.fk_joints(*q)['leg_len'] for q in estimate['joint_position']])
        r=estimate['pose_world'][:3,:3]
        attitude=[np.arctan2(r[2,1],r[2,2]),np.arcsin(np.clip(-r[2,0],-1.,1.))]
        return bool(np.linalg.norm(estimate['velocity_world'])<=.05 and abs(lengths-.30).max()<=.01
                    and np.max(abs(np.asarray(attitude)))<=np.deg2rad(5.))

    def _restore_ground(self,state,estimate,stamp):
        self._check_parked(state)
        if (state.jp!='DRIVE' or state.jp_pending or state.cmd_jump or state.cmd_jump_prepare
            or state.boot_t-state.jp_t0<3. or abs(state.L_cur-.30)>1e-9
            or not self.contact_estimate['support_recovery_candidate'] or not self._current_pose_ready(estimate)):
            raise ValueError('Cannot restore ground reference before the full classic recovery interval')
        previous=dict(takeoff_com_z=float(state.jp_takeoff_z),peak_com_z=float(state.jp_peak_z),was_air=bool(state.jp_was_air))
        # The original3s DRIVE recovery branch is already over; clear its stale
        # marker only,never reset physical/controller/observer state or clocks.
        state.jp_takeoff_z=0.
        state.ground_posture=self._parked;self.mode='GROUND'
        self.events.append(dict(time_s=float(stamp),event='ground_reference_restored',retired_jump_markers=previous,
                                estimator_reset=False,physical_success_claim=False))

    def evaluate(self,model,estimate,state):
        stamp=float(estimate['time_s'])
        if not math.isfinite(stamp) or (self.last_stamp is not None and stamp<=self.last_stamp):
            raise ValueError('One increasing controller clock across reference ownership changes required')
        if self.failure:raise ValueError('Prepared jump failed; stop the outer development trial')
        if self.mode=='RETURN_PENDING':self._restore_ground(state,estimate,stamp)
        if self.mode=='GROUND':
            self._ground.before_control(state,stamp)
            output=super().evaluate(model,estimate,state)
            self._ground.after_control(state,estimate,self.contact_estimate)
        else:
            self._check_parked(state)
            state.cmd_vel=.6 if self.profile=='forward_nominal' else 0.
            if self.land_time is not None and stamp>=self.land_time+1.:state.cmd_vel=0.
            state.cmd_turn=state.leg_ref=0.;state.cmd_jump=state.cmd_jump_prepare=False
            if not self.triggered and stamp-self.started>=.5-1e-9:
                state.cmd_jump=True;self.triggered=True
                self.events.append(dict(time_s=stamp,event='jump_triggered',profile=self.profile))
            output=super().evaluate(model,estimate,state)
            if self.thrust_diagnostic.get('requested',False):
                self.events.append(dict(time_s=stamp,event='classic_thrust_end_requested',**self.thrust_diagnostic))
            if self.diagnostic.get('invalid_reference',False):
                self.failure='invalid_precontact_reference'
                self.events.append(dict(time_s=stamp,event=self.failure,physical_success_claim=False))
            self.seen_phases.add(state.jp)
            if state.jp=='LAND' and self.land_time is None:self.land_time=stamp
            if ({'SQUAT','JUMP','FLY','LAND'}.issubset(self.seen_phases) and state.jp=='DRIVE'
                and state.boot_t-state.jp_t0>=3. and self.contact_estimate['support_recovery_candidate']
                and self._current_pose_ready(estimate) and abs(state.L_cur-.30)<=1e-9):
                self.mode='RETURN_PENDING'
                self.events.append(dict(time_s=stamp,event='public_jump_recovery_ready',physical_success_claim=False))
            elif self.failure is None and stamp-self.started>8.:
                self.failure='jump_execution_timeout'
                self.events.append(dict(time_s=stamp,event=self.failure,physical_success_claim=False))
        self.last_stamp=stamp
        self.last_executed_control=output.copy()
        return output
