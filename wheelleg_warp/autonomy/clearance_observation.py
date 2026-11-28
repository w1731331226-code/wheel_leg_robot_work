"""Versioned public voxel + ground-observation input shared by future rule/planner/RL consumers."""
import numpy as np
from wheelleg_warp.autonomy import ground_high_observation as ground,local_ray_space as space

CONTRACT='public_multiskill_observation_v0.3_ray_space_development'


def attach_space(features,observation):
    ground.checked_view(features)
    if str(observation['contract'])!=space.CONTRACT or abs(float(observation['time_s'])-float(features['time_s']))>1e-8:
        raise ValueError('Same current timestamp and declared public ray-space observation required')
    state=np.asarray(observation['state']);age=np.asarray(observation['age_s'])
    if (state.shape!=space.OUTPUT_SHAPE or age.shape!=state.shape or not np.isin(state,[space.UNKNOWN,space.FREE,space.OCCUPIED]).all()
        or not np.isfinite(age).all() or (age<0).any() or (age>space.MAX_AGE+1e-6).any()
        or ((state==space.UNKNOWN)&(abs(age-space.MAX_AGE)>1e-6)).any()):
        raise ValueError('Finite categorical voxel evidence and bounded ages required')
    return dict(features,contract=np.array(CONTRACT),ground_contract=np.array(ground.CONTRACT),
        space_contract=np.array(space.CONTRACT),space_time_s=np.array(float(observation['time_s'])),space_state=state.copy(),space_age_s=age.copy())


def checked_view(features):
    if str(features.get('contract'))!=CONTRACT or str(features.get('ground_contract'))!=ground.CONTRACT:
        raise ValueError('Explicit v0.3 consumer required;do not discard voxel data silently')
    old=dict(features,contract=np.array(ground.CONTRACT))
    attach_space(old,dict(contract=features['space_contract'],time_s=features['space_time_s'],state=features['space_state'],age_s=features['space_age_s']))
    return old


def submit_request(value,features,bridge,now):
    old=checked_view(features)
    return ground.submit_request(value,old,bridge,now)
