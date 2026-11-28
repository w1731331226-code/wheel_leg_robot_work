"""Ground-development observation v0.2; shared legacy map/proprioception plus owned targets/status.

The metadata projection has no controller/request methods. One bridge remains the
reference owner;v0.1 consumers must explicitly migrate instead of dropping new fields.
"""
from collections import deque
import numpy as np
from wheelleg_warp.autonomy import high_level_observation as base,high_level_decision as legacy,terrain_map as tm
from wheelleg_warp.autonomy.ground_skill_bridge import STATE_FIELDS

CONTRACT='public_multiskill_observation_v0.2_ground_development'
EXTRA_KEYS=('posture_reference_history','bridge_state_history','request_allowed_modes','formal_mode_admitted')


class GroundHighLevelObservation:
    def __init__(self,route):
        self.base=base.HighLevelObservation(route);self.metadata=deque(maxlen=base.HISTORY)

    def update(self,observation,estimate,bridge,public_contact):
        stamp=float(observation['time_s']);snapshot=bridge.snapshot(stamp)
        if not np.array_equal(public_contact,snapshot['public_contact']):raise ValueError('Observation support proxy differs from the executed feedback')
        value=self.base.update(observation,estimate,snapshot['projection'],snapshot['software_references'],public_contact)
        while self.metadata and self.metadata[0][0]<stamp-tm.MAX_AGE-1e-9:self.metadata.popleft()
        self.metadata.append((stamp,snapshot))
        ref=np.zeros((base.HISTORY,6),dtype=np.float32);state=np.zeros((base.HISTORY,len(STATE_FIELDS)),dtype=np.float32)
        indices=[base.EXECUTION_FIELDS.index('new_request_allowed_'+name) for name in base.SKILLS]
        for i,(time,old) in enumerate(reversed(self.metadata)):
            assert value['history_valid'][i] and abs(float(value['history_dt_s'][i])-(stamp-time))<1e-6
            ref[i]=old['reference'];state[i]=old['state']
            # Override projected legacy permissions with the actual bridge's phase/parameter-aware permissions for each historical frame.
            allowed=old['request_allowed_modes']
            value['execution_history'][i,indices]=[allowed[0],allowed[1],allowed[2] or allowed[3],allowed[4] or allowed[5]]
        value.update(contract=np.array(CONTRACT),base_contract=np.array(base.CONTRACT),posture_reference_history=ref,
            bridge_state_history=state,request_allowed_modes=snapshot['request_allowed_modes'].copy(),formal_mode_admitted=snapshot['formal_mode_admitted'].copy())
        return value


def checked_view(features):
    if str(features.get('contract'))!=CONTRACT or str(features.get('base_contract'))!=base.CONTRACT:
        raise ValueError('Ground observation v0.2 required;do not silently use legacy permissions')
    old=dict(features,contract=np.array(base.CONTRACT));legacy.public_view(old)  # Validate existing causal map/proprioception/history fields.
    shapes={'posture_reference_history':(3,6),'bridge_state_history':(3,len(STATE_FIELDS)),
            'request_allowed_modes':(6,),'formal_mode_admitted':(6,)}
    arrays={k:np.asarray(features[k]) for k in shapes}
    if any(a.shape!=shapes[k] or not np.isfinite(a).all() for k,a in arrays.items()):raise ValueError('Finite current/history ground reference fields required')
    if any(arrays[k].dtype!=np.bool_ for k in ('request_allowed_modes','formal_mode_admitted')):raise ValueError('Boolean mode masks required')
    padding=~np.asarray(features['history_valid'])
    if arrays['posture_reference_history'][padding].any() or arrays['bridge_state_history'][padding].any():raise ValueError('Missing ground history must remain empty')
    return arrays


def submit_request(value,features,bridge,now):
    arrays=checked_view(features)
    if not np.isfinite(now) or abs(float(features['time_s'])-now)>1e-8:raise ValueError('Synchronized current observation required')
    snapshot=bridge.snapshot(float(now))
    if not np.array_equal(arrays['posture_reference_history'][0],snapshot['reference']):raise ValueError('Stale or altered accepted/applied posture references')
    if not np.array_equal(arrays['request_allowed_modes'],snapshot['request_allowed_modes']):raise ValueError('Forged or stale ground request permissions')
    if arrays['formal_mode_admitted'].any():raise ValueError('Development bridge has no formal training admission')
    return bridge.request(value,float(now))
