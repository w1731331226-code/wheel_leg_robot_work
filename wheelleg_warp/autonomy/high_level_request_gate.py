"""Shared ground-development request domain for rule, planner and sampled policies."""
import math
import numpy as np
from wheelleg_warp.autonomy import clearance_observation as view,high_level_actions as action


def available_modes(features,mode_mask):
    view.checked_view(features)
    declared=np.asarray(mode_mask)
    if declared.shape!=(6,) or declared.dtype!=np.bool_ or not declared.any() or declared[2:].any():
        raise ValueError('Explicit current ground-development domain required')
    if np.asarray(features['formal_mode_admitted']).any():
        raise ValueError('This shared ground gate does not grant formal skill qualification')
    return declared&np.asarray(features['request_allowed_modes'])


def submit_request(request,features,bridge,now,*,mode_mask,lower,upper):
    available=available_modes(features,mode_mask)
    lo=np.asarray(lower,dtype=np.float32);hi=np.asarray(upper,dtype=np.float32)
    if (lo.shape!=(6,action.WIDTH) or hi.shape!=lo.shape or not np.isfinite(lo).all()
        or not np.isfinite(hi).all() or (hi<lo).any()):
        raise ValueError('Finite ordered named-parameter bounds required')
    if not isinstance(request,dict) or set(request)!={'mode','skill','parameters'} or request['mode'] not in action.MODES:
        raise ValueError('Same exact named request schema for every method')
    mode=action.MODES.index(request['mode']);names=action.PARAMETERS[mode]
    if (request['skill']!=action.MODE_SKILLS[mode] or not isinstance(request['parameters'],dict)
        or set(request['parameters'])!=set(names) or not available[mode]):
        raise ValueError('Available mode and matching skill-specific parameters required')
    for i,name in enumerate(names):
        x=request['parameters'][name]
        if isinstance(x,(bool,np.bool_)) or not isinstance(x,(int,float,np.integer,np.floating)) or not math.isfinite(float(x)):
            raise ValueError('Finite real task parameters required;no motor commands')
        # Match the sampler's float32 representation; preserve the original
        # request for executor canonicalization and policy likelihood accounting.
        if not lo[mode,i]<=np.float32(x)<=hi[mode,i]:
            raise ValueError('Request outside the shared development parameter domain')
    return view.submit_request(request,features,bridge,now)
