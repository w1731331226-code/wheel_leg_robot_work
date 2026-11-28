"""One ground-reference owner for named high-level requests, fixed classic execution.

This is a development bridge. Step/Jump and formal training admission remain off.
Numerical boxes permit software/controlled development, not certified motion domains.
"""
import math
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
from wheelleg_warp.autonomy.ground_posture import GroundPostureReference
from wheelleg_warp.autonomy.high_level_actions import MODES,MODE_SKILLS,PARAMETERS
from wheelleg_warp.autonomy.classic_skill_tree import Roll,AdjustLegs
from wheelleg_warp.autonomy.sensor_jump_control import SensorJumpControl
from wheelleg_warp.autonomy.high_level_posture import reference_features
import wheelleg_sim as sim

CONTRACT='owned_ground_skill_bridge_development_v0.2'
STATE_FIELDS=('development_postures_enabled','reference_pending','measured_target_met','stationary_recovery_proxy',
              'reference_age_s','last_request_present','last_request_accepted','last_request_continued','executor_fault')


def decode_request(value):
    if (not isinstance(value,dict) or set(value)!={'mode','skill','parameters'}
        or not isinstance(value['mode'],str) or value['mode'] not in MODES):
        raise ValueError('Exact named mode/skill/parameters request required')
    i=MODES.index(value['mode']);p=value['parameters']
    if value['skill']!=MODE_SKILLS[i] or not isinstance(p,dict) or set(p)!=set(PARAMETERS[i]):
        raise ValueError('Declared mode-specific parameters required;motor fields are forbidden')
    if any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,float,np.integer,np.floating)) or not math.isfinite(v) for v in p.values()):
        raise ValueError('Finite real task parameters required')
    return dict(mode=value['mode'],skill=value['skill'],parameters={k:float(p[k]) for k in PARAMETERS[i]})


def rolling_request(speed=0.,yaw=0.,left=.15,right=.15,roll=0.):
    return dict(mode='Roll',skill='Roll',parameters=dict(speed_m_s=speed,yaw_rate_rad_s=yaw,left_length_m=left,right_length_m=right,roll_rad=roll))


class GroundSkillBridge:
    contract=CONTRACT
    yaw_limit_rad_s = .3
    forward_limit_m_s = .4

    def __init__(self,*,development_postures=False):
        if type(development_postures) is not bool:raise ValueError('Explicit development posture flag required')
        self.development_postures=development_postures
        self._reference=GroundPostureReference()
        self._request=decode_request(rolling_request())
        self._last_control=self._last_feedback=None
        self._command_since=self._reference_since=0.
        self._deadline=None;self._bound=False;self._phase='DRIVE'
        self._supported=self._stationary=self._target_met=self._recovered=False
        self._contact=np.zeros(2,dtype=bool)
        self._last_event=None;self.events=[];self.failure=None

    def _clock(self,stamp):
        if isinstance(stamp,(bool,np.bool_)) or not math.isfinite(stamp) or stamp<0:
            raise ValueError('Finite nonnegative current software clock required')
        stamp=float(stamp)
        expected=0. if self._last_feedback is None else self._last_feedback
        if abs(stamp-expected)>1e-8:raise ValueError('Request/observation must match the latest completed feedback tick')
        return stamp

    def request_permissions(self):
        free=not self.failure and self._phase=='DRIVE'
        return np.array([free,free and self._supported and self._stationary,False,False,False,False],dtype=bool)

    def _event(self,value,stamp,reason,*,continued=False):
        event=dict(time_s=stamp,request=dict(value,parameters=dict(value['parameters'])),
                   accepted=reason is None and not continued,continued=continued,reason=reason,
                   accepted_request=deepcopy(self._request) if reason is None or continued else None)
        self._last_event=event;self.events.append(event)
        return deepcopy(event)

    def _canonical_ground(self, value):
        accepted=deepcopy(value);p=accepted['parameters'];epsilon=1e-7
        lower=self._reference.minimum_length_m
        limits={'left_length_m':(lower,.30),'right_length_m':(lower,.30),'roll_rad':(-math.radians(5.),math.radians(5.))}
        if value['mode']=='Roll':limits.update(speed_m_s=(-.4,self.forward_limit_m_s),yaw_rate_rad_s=(-self.yaw_limit_rad_s,self.yaw_limit_rad_s))
        for key,(low,high) in limits.items():
            if p[key]<low-epsilon or p[key]>high+epsilon:raise ValueError('Ground development parameter envelope exceeded')
            # Fixed float32 policy bounds differ slightly from their physical decimal values.
            if abs(p[key]-low)<=epsilon:p[key]=low
            elif abs(p[key]-high)<=epsilon:p[key]=high
        difference=p['left_length_m']-p['right_length_m']
        limit=self._reference.maximum_difference_m
        if limit<abs(difference)<=limit+epsilon:p['right_length_m']=p['left_length_m']-math.copysign(limit,difference)
        return accepted

    def request(self,value,stamp):
        value=decode_request(value);stamp=self._clock(stamp)
        if value['mode'] not in ('Roll','AdjustLegs'):
            return self._event(value,stamp,'skill_not_admitted_on_current_ground_platform')
        accepted=self._canonical_ground(value);p=accepted['parameters']
        if not self.development_postures and max(abs(p['left_length_m']-.15),abs(p['right_length_m']-.15),abs(p['roll_rad']))<=1e-7:
            p['left_length_m']=p['right_length_m']=.15;p['roll_rad']=0.
        lengths,roll=self._reference._checked([p['left_length_m'],p['right_length_m']],p['roll_rad'])
        if self.failure or self._phase!='DRIVE':return self._event(value,stamp,'executor_fault_or_committed_phase')
        if not self.development_postures and (lengths.tolist()!=[.15,.15] or roll!=0.):
            return self._event(value,stamp,'posture_change_requires_explicit_bounded_development_run')
        if accepted==self._request:return self._event(value,stamp,'unchanged',continued=True)
        changed=not np.array_equal(lengths,self._reference.target_lengths_m) or roll!=self._reference.target_roll_rad
        motion=value['mode']=='Roll' and (p['speed_m_s']!=0. or p['yaw_rate_rad_s']!=0.)
        if (changed or motion or value['mode']=='AdjustLegs') and not self._supported:
            return self._event(value,stamp,'no_public_double_support_proxy')
        if value['mode']=='AdjustLegs' and not self._stationary:
            return self._event(value,stamp,'adjust_requires_stationary_public_state')
        if changed:
            duration=max(float(abs(lengths-self._reference.lengths_m).max())/.025,
                         abs(roll-self._reference.roll_rad)/math.radians(5.))
            self._reference.set_target(lengths,roll)
            self._reference_since=stamp;self._deadline=stamp+duration+3.  # Development tracking/recovery timeout,not a performance certificate.
            self._target_met=self._recovered=False
        self._request=accepted;self._command_since=stamp
        return self._event(value,stamp,None)

    def cancel(self,stamp):
        stamp=self._clock(stamp)
        if self.failure or self._phase!='DRIVE':raise ValueError('Cannot cancel an unavailable/committed ground controller')
        previous=self._request
        lengths=self._reference.lengths_m;roll=self._reference.roll_rad
        value=rolling_request(0.,0.,float(lengths[0]),float(lengths[1]),roll)
        self._reference.set_target(lengths,roll);self._request=decode_request(value)
        self._command_since=self._reference_since=stamp;self._deadline=stamp+3.
        self._target_met=self._recovered=False
        event=self._event(self._request,stamp,None);event['cancelled_mode']=previous['mode']
        self.events[-1]['cancelled_mode']=previous['mode']
        return event

    def before_control(self,state,stamp):
        if not math.isfinite(stamp) or stamp<0 or (self._last_control is not None and stamp<=self._last_control):
            raise ValueError('Strictly increasing ground control clock required')
        if self.failure:raise ValueError('Ground executor fault;stop the outer trial before further integration')
        existing=getattr(state,'ground_posture',None)
        if (existing is not None and existing is not self._reference) or (self._bound and existing is None):
            raise ValueError('Another reference owner cannot be mixed with this bridge')
        p=self._request['parameters']
        if not np.array_equal(self._reference.target_lengths_m,[p['left_length_m'],p['right_length_m']]) or self._reference.target_roll_rad!=p['roll_rad']:
            raise ValueError('Accepted posture target was changed outside the request owner')
        self._reference.validate_for(state)  # No clock/output mutation before initialization/phase checks.
        state.ground_posture=self._reference;self._bound=True
        state.cmd_vel=p.get('speed_m_s',0.);state.cmd_turn=p.get('yaw_rate_rad_s',0.)
        state.leg_ref=0.;state.cmd_jump=state.cmd_jump_prepare=False
        self._last_control=float(stamp)

    def after_control(self,state,estimate,confidence):
        stamp=float(estimate['time_s'])
        if self._last_control is None or abs(stamp-self._last_control)>1e-8 or (self._last_feedback is not None and stamp<=self._last_feedback):
            raise ValueError('One synchronized feedback update per control tick required')
        q=np.asarray(estimate['joint_position']);velocity=np.asarray(estimate['velocity_world']);rotation=np.asarray(estimate['pose_world'])[:3,:3]
        contact=np.asarray(confidence['contact'])
        if q.shape!=(2,2) or velocity.shape!=(3,) or rotation.shape!=(3,3) or contact.shape!=(2,) or contact.dtype!=np.bool_ or not all(np.isfinite(x).all() for x in (q,velocity,rotation)):
            raise ValueError('Finite public encoders/estimated motion and boolean support proxies required')
        self._phase=state.jp;self._last_feedback=stamp
        self._contact=contact.copy()
        self._supported=bool(contact.all());self._stationary=bool(np.linalg.norm(velocity)<=.05)
        lengths=np.array([sim.fk_joints(*x)['leg_len'] for x in q])
        roll=float(np.arctan2(rotation[2,1],rotation[2,2]))
        pitch=float(np.arcsin(np.clip(-rotation[2,0],-1.,1.)))
        pending=bool(abs(self._reference.lengths_m-self._reference.target_lengths_m).max()>1e-8 or abs(self._reference.roll_rad-self._reference.target_roll_rad)>1e-8)
        self._target_met=bool(not pending and abs(lengths-self._reference.target_lengths_m).max()<=.01
            and max(abs(roll-self._reference.target_roll_rad),abs(pitch))<=math.radians(5.))
        self._recovered=bool(self._target_met and self._stationary and confidence['support_recovery_candidate'])
        if self._deadline is not None and stamp>self._deadline and not self._target_met:
            self.failure='posture_tracking_timeout';self.events.append(dict(time_s=stamp,event=self.failure,physical_success_claim=False))

    def snapshot(self,stamp):
        stamp=self._clock(stamp)
        if self._last_feedback is None:raise ValueError('No completed public feedback for a high-level observation')
        reference=reference_features(self._reference)['values']
        pending=bool(abs(self._reference.lengths_m-self._reference.target_lengths_m).max()>1e-8 or abs(self._reference.roll_rad-self._reference.target_roll_rad)>1e-8)
        fields=np.array([self.development_postures,pending,self._target_met,self._recovered,stamp-self._reference_since,
            self._last_event is not None,bool(self._last_event and self._last_event['accepted']),
            bool(self._last_event and self._last_event['continued']),bool(self.failure)],dtype=np.float32)
        p=self._request['parameters'];command=Roll(p['speed_m_s'],p['yaw_rate_rad_s']) if self._request['mode']=='Roll' else AdjustLegs(float(self._reference.target_lengths_m.mean()))
        projection=SimpleNamespace(command=command,phase=self._phase,last_time=stamp,command_since=self._command_since,
            phase_since=0.,committed=False,supported=self._supported,failure=self.failure,available_skills=('Roll','AdjustLegs'))
        return dict(time_s=stamp,reference=reference,state=fields,request_allowed_modes=self.request_permissions(),
            public_contact=self._contact.copy(),
            formal_mode_admitted=np.zeros(6,dtype=bool),projection=projection,
            software_references=np.array([p.get('speed_m_s',0.),p.get('yaw_rate_rad_s',0.),self._reference.lengths_m.mean()]))


class GroundSkillExecutor(SensorJumpControl):
    def __init__(self,model,nominal,*,development_postures=False):
        super().__init__(model,use_com_force=True,force_derivative_order=2,immediate_model_unload=True,nominal_wheel_model=nominal)
        self.bridge=GroundSkillBridge(development_postures=development_postures)

    def evaluate(self,model,estimate,state):
        self.bridge.before_control(state,float(estimate['time_s']))
        output=super().evaluate(model,estimate,state)
        self.bridge.after_control(state,estimate,self.contact_estimate)
        return output
