"""Frozen development actor for shared fixed-preparation/Jump execution records.

Ground references are held by Roll; AdjustLegs selects the opposite fixed
15/30cm preparation pose. JumpForward has no continuous parameters. Step and
stationary Jump remain unavailable. This is not the final parameterized library.
"""
from copy import deepcopy
import math
import numpy as np
import torch
from wheelleg_warp.autonomy import prepared_skill_interface as api,high_level_network as network
from wheelleg_warp.autonomy import high_level_actions as action,high_level_observation as base,local_ray_space as space
from wheelleg_warp.autonomy.high_level_collector import PreparedExecutionCollector,policy_fingerprint
from wheelleg_warp.autonomy.high_level_time import duration_gae

KEYS=(*base.FEATURE_KEYS[5:7],'prepared_reference_history','prepared_reference_available',
      'history_valid','history_dt_s','waypoints_relative_m','waypoint_valid')
BODY_WIDTH=3*len(base.PROPRIO_FIELDS)+3*len(base.EXECUTION_FIELDS)+18+3+3+3+4+2+6


def tensors(features,device='cpu'):
    api.checked_spatial(features)
    state=np.asarray(features['space_state']);age=np.asarray(features['space_age_s']);valid=np.asarray(features['map_valid_history'])
    image=np.concatenate([(state==space.OCCUPIED).astype(np.float32),(state==space.FREE).astype(np.float32),age.astype(np.float32)/space.MAX_AGE,
        np.where(valid,np.clip(features['map_height_history_m']/.6,-1,1),0).astype(np.float32),valid.astype(np.float32),np.asarray(features['map_age_history_s'],np.float32)/space.MAX_AGE])
    body=np.concatenate([*[np.asarray(features[k],np.float32).ravel() for k in KEYS],np.asarray(features['execution_snapshot']['request_allowed_modes'],np.float32)])
    if body.shape!=(BODY_WIDTH,) or not np.isfinite(body).all():raise ValueError('Explicit prepared body width required')
    return torch.as_tensor(image,device=device),torch.as_tensor(body,device=device)


class PreparedActorCritic(network.PublicActorCritic):
    def __init__(self):super().__init__(body_width=BODY_WIDTH)


def shared_domain(features,*,roll_speed_limit_m_s=.1):
    api.checked_spatial(features)
    if isinstance(roll_speed_limit_m_s,bool) or not math.isfinite(roll_speed_limit_m_s) or not 0<roll_speed_limit_m_s<=.4:
        raise ValueError('Explicit common development Roll speed limit in(0,.4] required')
    mask=np.asarray(features['execution_snapshot']['request_allowed_modes']).copy()
    mask[2:5]=False
    if not features['prepared_reference_available'][0] or not mask.any():
        raise ValueError('No new decision during commitment or unavailable ground reference')
    accepted=np.asarray(features['prepared_reference_history'][0,3:6],np.float32)
    lo=np.zeros((6,action.WIDTH),np.float32);hi=lo.copy()
    lo[0,:5]=[0.,0.,*accepted];hi[0,:5]=[roll_speed_limit_m_s,0.,*accepted]
    target=.15 if np.max(abs(accepted-[.3,.3,0.]))<1e-7 else .30
    lo[1,:3]=hi[1,:3]=[target,target,0.]
    # Fixed Jump has no continuous dimensions or ignored distance/leg commands.
    return mask,lo,hi


def named_request(mode,parameters):
    if mode==5:
        if np.asarray(parameters).shape!=(action.WIDTH,) or np.any(np.asarray(parameters)!=0):
            raise ValueError('Fixed Jump padding must be zero')
        return deepcopy(api.FIXED_REQUEST)
    if mode not in (0,1):raise ValueError('Unqualified skill branch')
    return action.SkillParameterDistribution.named_request(mode,parameters)


class PreparedPolicyCollector(PreparedExecutionCollector):
    def __init__(self,model,interface,*,episode_id,gamma=.99,reference_s=.1,roll_speed_limit_m_s=.1):
        if not isinstance(model,PreparedActorCritic):raise ValueError('Prepared input schema model required')
        if isinstance(roll_speed_limit_m_s,bool) or not math.isfinite(roll_speed_limit_m_s) or not 0<roll_speed_limit_m_s<=.4:
            raise ValueError('Explicit common Roll speed envelope required')
        self.roll_speed_limit_m_s=float(roll_speed_limit_m_s)
        self._model=deepcopy(model).eval();self._model.requires_grad_(False)
        self.policy_id=policy_fingerprint(self._model);self.device=next(self._model.parameters()).device
        super().__init__(interface,episode_id=episode_id,producer_id=self.policy_id,gamma=gamma,reference_s=reference_s)

    def forward(self,features):
        image,body=tensors(features,self.device)
        with torch.no_grad():heads=self._model(image[None],body[None])
        if not all(torch.isfinite(v).all() for v in heads.values()):raise ValueError('Finite policy heads required')
        return heads

    def begin(self,*args,**kwargs):
        raise ValueError('Use sample to record the actual behavior probability')

    def sample(self,features,state,*,episode_id):
        if self._pending is not None or self.closed:raise ValueError('Cannot sample inside a pending/closed interval')
        if episode_id!=self.episode_id:raise ValueError('Same episode required')
        self._observation(features,state)
        mask,lo,hi=shared_domain(features,roll_speed_limit_m_s=self.roll_speed_limit_m_s);heads=self.forward(features)
        distribution=action.SkillParameterDistribution(heads['skill_logits'],heads['parameter_raw'],torch.tensor(mask,device=self.device)[None],
            torch.tensor(lo,device=self.device)[None],torch.tensor(hi,device=self.device)[None])
        mode,parameters=distribution.sample();logp=distribution.log_prob(mode,parameters)
        value=named_request(int(mode.item()),parameters[0].cpu().numpy())
        event=super().begin(value,features,state,episode_id=episode_id)
        self._pending.update(mode=int(mode.item()),parameters=parameters[0].cpu().numpy().copy(),available=mask,lower=lo,upper=hi,
            old_log_probability=float(logp.item()),value=float(heads['value'].item()),policy_id=self.policy_id,roll_speed_limit_m_s=self.roll_speed_limit_m_s)
        return event

    def finish(self,features,state,*,episode_id,terminated=False,truncated=False,terminal_bonus=0.):
        if self._pending is None or 'policy_id' not in self._pending:raise ValueError('An actually sampled interval is required')
        endpoint_value=float(self.forward(features)['value'].item())
        if not math.isfinite(endpoint_value):raise ValueError('Finite terminal observation value required')
        result=super().finish(features,state,episode_id=episode_id,terminated=terminated,truncated=truncated,terminal_bonus=terminal_bonus)
        self._records[-1].update(contract='prepared_sampled_policy_intervals_v1',ppo_likelihood_recorded=True,
            endpoint_value=endpoint_value,next_value=0. if terminated else endpoint_value)
        return result

    def close_episode(self,features,state,*,episode_id,terminated):
        if type(terminated) is not bool:raise ValueError('Declare true terminal versus time-limit truncation')
        return self.finish(features,state,episode_id=episode_id,terminated=terminated,truncated=not terminated)

    def diagnostic_gae(self,*,trace_lambda=.95):
        if self._pending is not None or not self.closed or not self._records:
            raise ValueError('An explicitly closed sampled episode is required')
        values=[torch.tensor([[r[k]] for r in self._records],dtype=torch.float64)
                for k in ('discounted_reward','value','next_value','duration_s')]
        flags=[torch.tensor([[r[k]] for r in self._records],dtype=torch.bool) for k in ('terminated','truncated')]
        advantage,returns=duration_gae(*values,*flags,gamma=self.gamma,reference_s=self.reference_s,trace_lambda=trace_lambda)
        return dict(advantage=advantage[:,0],returns=returns[:,0],formal_training_eligible=False)
