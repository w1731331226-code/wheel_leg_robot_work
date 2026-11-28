"""Explicit exact-zero atom for the prepared straight-Roll development action.

No new low-level skill or motor control. Old Beta samplers/checkpoints keep their semantics.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli
from wheelleg_warp.autonomy import prepared_policy as prepared,high_level_actions as action
from wheelleg_warp.autonomy.high_level_collector import PreparedExecutionCollector

CONTRACT='prepared_stop_sampled_policy_intervals_v1'

def task_modes(value=None):
    mask=np.ones(len(action.MODES),bool) if value is None else np.asarray(value)
    if mask.shape!=(len(action.MODES),) or mask.dtype!=np.bool_ or not mask.any():
        raise ValueError('Explicit nonempty boolean task-mode mask required')
    return mask.copy()

class RollStopDistribution:
    """Categorical skill; Roll speed has mass at zero plus the original affine Beta."""
    def __init__(self,logits,raw,available,lower,upper,stop_logits):
        self.base=action.SkillParameterDistribution(logits,raw,available,lower,upper)
        if (stop_logits.shape!=(len(logits),) or stop_logits.device!=logits.device or stop_logits.dtype!=logits.dtype
            or not torch.isfinite(stop_logits).all()):raise ValueError('Matched finite stop logits required')
        roll=available[:,0]
        if ((roll&((lower[:,0,0]!=0)|(upper[:,0,0]<=0))).any() or self.base.active[:,0,1:].any()
            or (roll&((lower[:,0,1]!=0)|(upper[:,0,1]!=0))).any()):
            raise ValueError('Prepared straight Roll with only nonnegative forward speed variable required')
        self.stop=Bernoulli(logits=stop_logits)

    def sample(self):
        mode,parameters=self.base.sample()
        stopped=(mode==0)&self.stop.sample().bool()
        parameters[:,0]=torch.where(stopped,torch.zeros_like(parameters[:,0]),parameters[:,0])
        return mode,parameters

    def log_prob(self,mode,parameters):
        # Validate ordinary shapes/types before indexing or deriving the atom flag.
        if mode.shape!=(len(self.base.batch),) or parameters.shape!=(len(self.base.batch),action.WIDTH):
            raise ValueError('Matched sampled modes and parameters required')
        stopped=(mode==0)&(parameters[:,0]==0)
        safe=parameters.clone()
        safe[:,0]=torch.where(stopped,(self.base.lower[:,0,0]+self.base.upper[:,0,0])/2,safe[:,0])
        ordinary=self.base.log_prob(mode,safe)
        half=torch.full_like(self.stop.logits,.5)
        speed_log=torch.distributions.Beta(self.base.beta.concentration1[:,0,0],self.base.beta.concentration0[:,0,0]).log_prob(half)-self.base.span[:,0,0].log()
        roll_log=torch.where(stopped,ordinary-speed_log+self.stop.log_prob(torch.ones_like(half)),ordinary+self.stop.log_prob(torch.zeros_like(half)))
        return torch.where(mode==0,roll_log,ordinary)

    def entropy(self):
        speed_entropy=self.base.beta.entropy()[:,0,0]+self.base.span[:,0,0].log()
        return self.base.entropy()+self.base.category.probs[:,0]*(self.stop.entropy()-self.stop.probs*speed_entropy)

def distribution(heads,available,lower,upper):
    return RollStopDistribution(heads['skill_logits'],heads['parameter_raw'],available,lower,upper,heads['roll_stop_logits'])

class StopPreparedActorCritic(prepared.PreparedActorCritic):
    def __init__(self,*,initial_stop_probability=.1):
        if not math.isfinite(initial_stop_probability) or not 0<initial_stop_probability<1:
            raise ValueError('Explicit finite stop prior inside(0,1) required')
        super().__init__();self.stop_head=nn.Linear(self.skill_head.in_features,1)
        nn.init.zeros_(self.stop_head.weight)
        nn.init.constant_(self.stop_head.bias,math.log(initial_stop_probability/(1-initial_stop_probability)))

    def forward(self,image,body):
        hidden=self.encode(image,body)
        return dict(skill_logits=self.skill_head(hidden),parameter_raw=self.parameter_head(hidden).reshape(-1,len(action.MODES),action.WIDTH,2),
            value=self.value_head(hidden).squeeze(-1),roll_stop_logits=self.stop_head(hidden).squeeze(-1))

class StopPreparedPolicyCollector(prepared.PreparedPolicyCollector):
    def __init__(self,model,interface,*,task_mode_mask=None,**kwargs):
        if type(model) is not StopPreparedActorCritic:raise ValueError('Explicit stop-policy model required')
        self.task_mode_mask=tuple(task_modes(task_mode_mask).tolist())
        super().__init__(model,interface,**kwargs)

    def sample(self,features,state,*,episode_id):
        if self._pending is not None or self.closed or episode_id!=self.episode_id:
            raise ValueError('One sampled decision per open interval and matching episode required')
        self._observation(features,state)
        mask,lo,hi=prepared.shared_domain(features,roll_speed_limit_m_s=self.roll_speed_limit_m_s)
        mask &= np.asarray(self.task_mode_mask,bool)
        if not mask.any():raise ValueError('No task-admitted executable mode at this decision')
        heads=self.forward(features)
        d=distribution(heads,torch.tensor(mask,device=self.device)[None],torch.tensor(lo,device=self.device)[None],torch.tensor(hi,device=self.device)[None])
        mode,parameters=d.sample();logp=d.log_prob(mode,parameters)
        request=prepared.named_request(int(mode.item()),parameters[0].cpu().numpy())
        event=PreparedExecutionCollector.begin(self,request,features,state,episode_id=episode_id)
        self._pending.update(mode=int(mode.item()),parameters=parameters[0].cpu().numpy().copy(),available=mask,lower=lo,upper=hi,
            old_log_probability=float(logp.item()),value=float(heads['value'].item()),policy_id=self.policy_id,
            roll_speed_limit_m_s=self.roll_speed_limit_m_s,roll_stop_sampled=bool(mode.item()==0 and parameters[0,0].item()==0),
            task_mode_mask=np.asarray(self.task_mode_mask,bool))
        return event

    def finish(self,*args,**kwargs):
        result=super().finish(*args,**kwargs)
        self._records[-1]['contract']=CONTRACT
        return result
