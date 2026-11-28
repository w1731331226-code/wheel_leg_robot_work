"""Parameterized classic spatial hop; development interface, not a qualified general terrain skill."""
import ast
import inspect
import math
from dataclasses import dataclass
from types import FunctionType,SimpleNamespace
import numpy as np
from rm_controller import SixStateController
import wheelleg_sim as sim
from wheelleg_warp.autonomy.jump_skill import force_variant
from wheelleg_warp.autonomy.sensor_jump_control import SensorJumpControl
from wheelleg_warp.autonomy.prepared_jump_bridge import PreparedJumpExecutor


@dataclass(frozen=True)
class HopParameters:
    commit_x_m: float
    com_vz_limit_m_s: float
    force_scale: float=.24
    approach_speed_m_s: float=1.
    preparation_distance_m: float=2.2
    postlanding_forward_s: float=.12
    timeout_s: float=10.
    momentum_roll_rate_rad_s: float|None=None


class PositionHoldLQR(SixStateController):
    def __init__(self,model,design):
        super().__init__(model,design=design);self.hold_x=None

    def apply(self,model,data,state):
        if self.hold_x is not None and state.jp=='DRIVE':self.stop_xy=np.array([self.hold_x,0.])
        super().apply(model,data,state)


def contact_qualified_control(scale):
    control=force_variant(scale)
    tree=ast.parse(inspect.getsource(sim.control))
    old=ast.parse('st.jp_was_air and not airborne and jp_el > 0.05',mode='eval').body
    targets=[node for node in ast.walk(tree) if isinstance(node,ast.If) and ast.dump(node.test)==ast.dump(old)]
    if len(targets)!=1:raise RuntimeError('Expected one classic FLY-to-LAND predicate')
    test=targets[0].test
    test.values[1]=ast.copy_location(ast.Name(id='contact',ctx=ast.Load()),test.values[1])
    namespace=control.__globals__.copy()
    exec(compile(ast.fix_missing_locations(tree),sim.__file__+':contact_qualified','exec'),namespace)
    return namespace['control']


def execute_classic(owner,model,feedback,state):
    owner.classic_calls+=1
    owner.classic_control(model,feedback,state,residual=owner)


dispatch=SimpleNamespace(PrecontactJump=SimpleNamespace(__call__=execute_classic))
original=SensorJumpControl.evaluate


class ProfiledFeedback(SensorJumpControl):
    evaluate=FunctionType(original.__code__,dict(original.__globals__,precontact_jump=dispatch),
        'profiled_public_evaluate',original.__defaults__,original.__closure__)


class SpatialHopExecutor(PreparedJumpExecutor,ProfiledFeedback):
    def __init__(self,model,nominal,parameters:HopParameters):
        self.classic_calls=0;self.prepare_sent=False
        super().__init__(model,nominal,takeoff_momentum_guard=True,per_leg_landing=True)
        self.configure(parameters)

    def configure(self,parameters:HopParameters):
        if self.mode!='GROUND':raise ValueError('Configure the next spatial hop only during ground ownership')
        p=parameters;values=(p.commit_x_m,p.com_vz_limit_m_s,p.approach_speed_m_s,p.preparation_distance_m,p.postlanding_forward_s,p.timeout_s)
        if not all(math.isfinite(x) for x in values) or min(p.com_vz_limit_m_s,p.approach_speed_m_s,p.preparation_distance_m,p.timeout_s)<=0 or p.postlanding_forward_s<0:
            raise ValueError('Finite spatial hop parameters with positive motion/time values required')
        if p.momentum_roll_rate_rad_s is not None and (not math.isfinite(p.momentum_roll_rate_rad_s) or p.momentum_roll_rate_rad_s<0):
            raise ValueError('Optional roll-rate trigger must be finite and nonnegative')
        control=contact_qualified_control(p.force_scale)
        self.parameters=p;self.commit_x=p.commit_x_m;self.prepare_x=p.commit_x_m-p.preparation_distance_m
        self.classic_control=control

    def request_jump(self,state,profile,stamp):
        event=super().request_jump(state,profile,stamp)
        if event['accepted']:self.prepare_sent=False
        return event

    def request_thrust_end(self,e,state,relative,relative_velocity,dt):
        enabled=self.mode=='JUMP' and self.profile=='forward_nominal' and state.jp=='JUMP'
        self.thrust_diagnostic=dict(enabled=enabled,requested=False)
        if not enabled:return False
        p=self.parameters;velocity=e['velocity_world']+e['pose_world'][:3,:3]@(np.cross(e['gyro'],relative)+relative_velocity)
        age=state.boot_t+dt-state.jp_t0;roll_rate=float(e['gyro'][0])
        roll_ok=p.momentum_roll_rate_rad_s is None or abs(roll_rate)>=p.momentum_roll_rate_rad_s
        requested=bool(age>.02 and velocity[2]>=p.com_vz_limit_m_s and roll_ok and e['velocity_world'][2]>.20)
        self.thrust_diagnostic=dict(enabled=True,requested=requested,push_age_s=float(age),public_com_vz_m_s=float(velocity[2]),
            public_roll_rate_rad_s=roll_rate,target_com_vz_m_s=p.com_vz_limit_m_s,contact_state_not_overridden=True,physical_flight_claim=False)
        return requested

    def evaluate(self,model,e,state):
        if self.mode!='JUMP':return super().evaluate(model,e,state)
        p=self.parameters;stamp=float(e['time_s']);x=float(e['position_world'][0])
        if self.failure:raise ValueError('Spatial hop failed: '+self.failure)
        self._check_parked(state);state.cmd_vel=p.approach_speed_m_s
        if self.land_time is not None and stamp>=self.land_time+p.postlanding_forward_s:state.cmd_vel=0.
        state.cmd_turn=state.leg_ref=0.;state.cmd_jump=False
        state.cmd_jump_prepare=not self.triggered and x>=self.prepare_x
        if state.cmd_jump_prepare and not self.prepare_sent:
            self.prepare_sent=True;self.events.append(dict(time_s=stamp,event='spatial_prepare_requested',public_x_m=x,prepare_x_m=self.prepare_x))
        if not self.triggered and x>=self.commit_x:
            state.cmd_jump=True;self.triggered=True
            self.events.append(dict(time_s=stamp,event='jump_triggered',profile=self.profile,public_x_m=x,commit_x_m=self.commit_x,
                public_software_preparing=bool(state.jp_preparing),public_ready_age_s=float(state.boot_t-state.jp_ready_t)))
        output=ProfiledFeedback.evaluate(self,model,e,state)
        if self.thrust_diagnostic.get('requested',False):self.events.append(dict(time_s=stamp,event='classic_thrust_end_requested',**self.thrust_diagnostic))
        if self.diagnostic.get('invalid_reference',False):
            self.failure='invalid_precontact_reference';self.events.append(dict(time_s=stamp,event=self.failure,physical_success_claim=False))
        self.seen_phases.add(state.jp)
        if state.jp=='LAND' and self.land_time is None:self.land_time=stamp
        if ({'SQUAT','JUMP','FLY','LAND'}<=self.seen_phases and state.jp=='DRIVE' and state.boot_t-state.jp_t0>=3.
            and self.contact_estimate['support_recovery_candidate'] and self._current_pose_ready(e) and abs(state.L_cur-.30)<=1e-9):
            self.mode='RETURN_PENDING';self.events.append(dict(time_s=stamp,event='public_jump_recovery_ready',physical_success_claim=False))
        elif self.failure is None and stamp-self.started>p.timeout_s:
            self.failure='jump_execution_timeout';self.events.append(dict(time_s=stamp,event=self.failure,physical_success_claim=False))
        self.last_stamp=stamp;self.last_executed_control=output.copy();return output
