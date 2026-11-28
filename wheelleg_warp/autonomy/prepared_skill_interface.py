"""Explicit fixed-template development channel; not the continuous PPO contract."""
from types import SimpleNamespace
from copy import deepcopy
from collections import deque
import numpy as np
from wheelleg_warp.autonomy import high_level_observation as base
from wheelleg_warp.autonomy import local_ray_space as space,high_level_decision as legacy
from wheelleg_warp.autonomy.classic_skill_tree import Jump
from wheelleg_warp.autonomy.ground_skill_bridge import STATE_FIELDS

CONTRACT='public_prepared_fixed_jump_development_v1'
SPATIAL_CONTRACT='public_prepared_spatial_development_v1'
FIXED_REQUEST=dict(mode='JumpForward',skill='Jump',parameters={})


class PreparedSkillInterface:
    def __init__(self,executor,*,development=False):
        if development is not True:
            raise ValueError('Explicit fixed-template development opt-in required')
        if not executor.per_leg_landing or not executor.takeoff_momentum_guard:
            raise ValueError('The tested forward template requires both classic options')
        self.executor=executor

    def snapshot(self,state,stamp):
        e=self.executor;e._request_clock(stamp)
        committed=e.mode!='GROUND'
        contact=np.asarray(e.contact_estimate['contact'])
        if contact.shape!=(2,) or contact.dtype!=np.bool_:
            raise ValueError('Current public support proxies required')
        ready=e.jump_rejection_reason(state,'forward_nominal',stamp) is None
        if committed:
            projection=SimpleNamespace(command=Jump('forward_nominal'),phase=state.jp,last_time=stamp,
                command_since=e.started,phase_since=stamp-max(0.,state.boot_t-state.jp_t0),
                committed=True,supported=bool(contact.all()),failure=e.failure,available_skills=('Roll','AdjustLegs','Jump'))
            posture=None
            allowed=np.zeros(6,dtype=bool)
        else:
            ground=e.bridge.snapshot(stamp);projection=ground['projection']
            posture=ground['reference'].copy();allowed=ground['request_allowed_modes'].copy()
            target=posture[3:6]
            fixed_prepare=(e.bridge._request['mode']=='AdjustLegs' and target[2]==0.
                and (np.allclose(target[:2],.15,atol=1e-7,rtol=0) or np.allclose(target[:2],.30,atol=1e-7,rtol=0)))
            recovered=bool(ground['state'][STATE_FIELDS.index('measured_target_met')]
                and ground['state'][STATE_FIELDS.index('stationary_recovery_proxy')]
                and not ground['state'][STATE_FIELDS.index('reference_pending')])
            if fixed_prepare and not recovered:
                allowed[:]=False;ready=False;projection.committed=True
        allowed[5]=ready
        return dict(contract=CONTRACT,time_s=float(stamp),projection=projection,public_contact=contact.copy(),
            software_references=np.array([state.cmd_vel,state.cmd_turn,state.L_cur]),
            ground_reference_suspended=committed,ground_reference=posture,
            request_allowed_modes=allowed,owner_mode=e.mode,profile=e.profile,
            fixed_jump_request=deepcopy(FIXED_REQUEST),formal_training_eligible=False,
            fixed_template_semantics=dict(approach_command_m_s=.6,trigger_delay_s=.5,
                stop_after_first_land_s=1.,minimum_drive_recovery_s=3.,required_start_leg_m=.30),
            landing_completed=bool(e.landing_control.completed),failure=e.failure)

    def request(self,value,state,stamp):
        self.executor._request_clock(stamp)
        if not isinstance(value,dict) or set(value)!={'mode','skill','parameters'}:
            raise ValueError('Exact named request required')
        if value['mode']=='JumpForward':
            if value!=FIXED_REQUEST:
                raise ValueError('Fixed Jump has no distance, leg or torque parameters')
            return self.executor.request_jump(state,'forward_nominal',stamp)
        if value['mode'] not in ('Roll','AdjustLegs'):
            raise ValueError('Only admitted ground requests and fixed forward Jump are supported')
        if self.executor.mode!='GROUND':
            return dict(accepted=False,reason='committed_fixed_jump',time_s=float(stamp))
        if not self.snapshot(state,stamp)['request_allowed_modes'][('Roll','AdjustLegs').index(value['mode'])]:
            return dict(accepted=False,reason='ground_request_not_currently_allowed',time_s=float(stamp))
        return self.executor.bridge.request(value,stamp)


class PreparedHighLevelObservation:
    def __init__(self,route):
        self.base=base.HighLevelObservation(route)
        self.references=deque(maxlen=base.HISTORY)

    def update(self,terrain,estimate,interface,state,*,spatial=None):
        snap=interface.snapshot(state,float(estimate['time_s']))
        features=self.base.update(terrain,estimate,snap['projection'],snap['software_references'],snap['public_contact'])
        # Permission bits must come from the real executor, not legacy skill defaults.
        for i,name in enumerate(base.SKILLS):
            allowed=snap['request_allowed_modes'];values=[allowed[0],allowed[1],False,allowed[5]]
            features['execution_history'][0,base.EXECUTION_FIELDS.index('new_request_allowed_'+name)]=values[i]
        features['execution_history'][0,base.EXECUTION_FIELDS.index('cancel_allowed')]=False
        # Store the corrected permissions in history before the next observation.
        self.base.frames[-1]['execution']=features['execution_history'][0].copy()
        result=dict(features,contract=np.array(CONTRACT),execution_snapshot={k:v for k,v in snap.items() if k!='projection'})
        stamp=float(estimate['time_s'])
        while self.references and self.references[0][0]<stamp-space.MAX_AGE-1e-9:self.references.popleft()
        self.references.append((stamp,snap['ground_reference']))
        if spatial is not None:
            refs=np.zeros((3,6),np.float32);available=np.zeros(3,dtype=bool)
            for i,(t,reference) in enumerate(reversed(self.references)):
                if reference is not None:refs[i]=reference;available[i]=True
            result.update(contract=np.array(SPATIAL_CONTRACT),prepared_reference_history=refs,
                prepared_reference_available=available,space_contract=spatial['contract'],space_time_s=spatial['time_s'],
                space_state=np.asarray(spatial['state']).copy(),space_age_s=np.asarray(spatial['age_s']).copy())
            checked_spatial(result)
        return result


def checked_spatial(features):
    if str(features.get('contract'))!=SPATIAL_CONTRACT:
        raise ValueError('Explicit prepared spatial contract required')
    legacy.public_view(dict(features,contract=np.array(base.CONTRACT)))
    state=np.asarray(features['space_state']);age=np.asarray(features['space_age_s'])
    stamp=float(features['space_time_s'])
    if (str(features['space_contract'])!=space.CONTRACT or not np.isfinite(stamp)
        or abs(stamp-float(features['time_s']))>1e-8 or state.shape!=space.OUTPUT_SHAPE or age.shape!=state.shape
        or not np.isin(state,[space.UNKNOWN,space.FREE,space.OCCUPIED]).all() or not np.isfinite(age).all()
        or (age<0).any() or (age>space.MAX_AGE+1e-6).any()
        or ((state==space.UNKNOWN)&(abs(age-space.MAX_AGE)>1e-6)).any()):
        raise ValueError('Current causal categorical voxel evidence required')
    ref=np.asarray(features['prepared_reference_history']);available=np.asarray(features['prepared_reference_available'])
    if (ref.shape!=(3,6) or available.shape!=(3,) or available.dtype!=np.bool_ or not np.isfinite(ref).all()
        or available[~np.asarray(features['history_valid'])].any() or ref[~available].any()):
        raise ValueError('Explicit available/suspended reference history required')
    snap=features['execution_snapshot'];mask=np.asarray(snap['request_allowed_modes'])
    if (mask.shape!=(6,) or mask.dtype!=np.bool_ or mask[2:5].any() or snap['formal_training_eligible']
        or abs(float(snap['time_s'])-stamp)>1e-8 or available[0]==snap['ground_reference_suspended']):
        raise ValueError('Current fixed-library metadata required')
    if available[0] and not np.array_equal(ref[0],snap['ground_reference']):
        raise ValueError('Current reference history differs from executor snapshot')
    permissions=[mask[0],mask[1],False,mask[5]]
    for i,name in enumerate(base.SKILLS):
        if features['execution_history'][0,base.EXECUTION_FIELDS.index('new_request_allowed_'+name)]!=permissions[i]:
            raise ValueError('Execution history permissions differ from executor snapshot')
    return features
