"""High-level request likelihoods only: no motor actions, rollout trainer or skill admission.

A branch is a skill plus a discrete side/template. The existing executor remains
responsible for legal parameters and commitment. Bounds are not capability certificates.
"""
import math
import torch
from torch.distributions import Beta, Categorical

MODES=('Roll','AdjustLegs','StepL','StepR','JumpStationary','JumpForward')
MODE_SKILLS=('Roll','AdjustLegs','Step','Step','Jump','Jump')
GROUND=('left_length_m','right_length_m','roll_rad')
PARAMETERS=(('speed_m_s','yaw_rate_rad_s',*GROUND),GROUND,
            ('approach_speed_m_s',*GROUND,'distance_m','lift_m','duration_s'),
            ('approach_speed_m_s',*GROUND,'distance_m','lift_m','duration_s'),
            ('approach_speed_m_s',*GROUND,'flight_distance_m','landing_length_m'),
            ('approach_speed_m_s',*GROUND,'flight_distance_m','landing_length_m'))
WIDTH=max(map(len,PARAMETERS))


def admitted_mode_mask(skill_permissions,mode_admitted):
    if (skill_permissions.ndim!=2 or skill_permissions.shape[1]!=4
        or mode_admitted.shape!=(skill_permissions.shape[0],len(MODES))
        or skill_permissions.dtype!=torch.bool or mode_admitted.dtype!=torch.bool
        or skill_permissions.device!=mode_admitted.device):
        raise ValueError('Runtime skill permissions and separately admitted side/template mask required')
    return skill_permissions[:,[0,1,2,2,3,3]]&mode_admitted


class SkillParameterDistribution:
    """Categorical branch × conditionally affine-Beta request parameters.

    Store the sampled request AND its sampling mask/bounds/old log probability.
    If execution rejects or modifies it, do not relabel it with another action's
    likelihood. A committed interval is not a new decision and must not call sample.
    """
    def __init__(self,logits,concentration_raw,available,lower,upper):
        if logits.ndim!=2 or logits.shape[0]==0 or logits.shape[1]!=len(MODES) or not logits.dtype.is_floating_point:
            raise ValueError('B×6 floating skill logits required')
        b,k=logits.shape
        if (concentration_raw.shape!=(b,k,WIDTH,2) or lower.shape!=(b,k,WIDTH) or upper.shape!=lower.shape
            or available.shape!=logits.shape or available.dtype!=torch.bool or not available.any(dim=1).all()
            or any(x.device!=logits.device for x in (concentration_raw,available,lower,upper))
            or any(x.dtype!=logits.dtype for x in (concentration_raw,lower,upper))
            or any(not torch.isfinite(x).all() for x in (logits,concentration_raw,lower,upper)) or (upper<lower).any()):
            raise ValueError('Finite matched heads/bounds and at least one available branch per decision required')
        used=torch.zeros((k,WIDTH),dtype=torch.bool,device=logits.device)
        for i,names in enumerate(PARAMETERS):used[i,:len(names)]=True
        if ((upper!=lower)&~used).any():raise ValueError('Padding dimensions must be fixed')
        self.lower,self.upper,self.available=lower,upper,available
        self.active=used[None]&(upper>lower)&available[:,:,None]
        self.span=torch.where(self.active,upper-lower,torch.ones_like(lower))
        concentrations=2.+18.*torch.sigmoid(concentration_raw)
        concentrations=torch.where(self.active[:,:,:,None],concentrations,torch.full_like(concentrations,2.))
        self.beta=Beta(concentrations[...,0],concentrations[...,1])
        self.category=Categorical(logits=logits.masked_fill(~available,-torch.inf))
        self.batch=torch.arange(b,device=logits.device)

    def sample(self):
        mode=self.category.sample()
        unit=self.beta.sample()[self.batch,mode]
        lo=self.lower[self.batch,mode];active=self.active[self.batch,mode]
        parameters=torch.where(active,lo+self.span[self.batch,mode]*unit,lo)
        return mode,parameters

    def log_prob(self,mode,parameters):
        b=len(self.batch)
        if (mode.shape!=(b,) or mode.dtype!=torch.long or mode.device!=self.lower.device
            or parameters.shape!=(b,WIDTH) or parameters.device!=self.lower.device or parameters.dtype!=self.lower.dtype
            or not torch.isfinite(parameters).all() or (mode<0).any() or (mode>=len(MODES)).any()):
            raise ValueError('Matched finite sampled branch and padded parameters required')
        if not self.available[self.batch,mode].all():raise ValueError('Unavailable branch has no request likelihood')
        lo=self.lower[self.batch,mode];span=self.span[self.batch,mode];active=self.active[self.batch,mode]
        unit=(parameters-lo)/span
        if ((active&((unit<=0)|(unit>=1)))|(~active&(parameters!=lo))).any():
            raise ValueError('Active parameters must be inside bounds;fixed/padding values must match exactly')
        unit=torch.where(active,unit,torch.full_like(unit,.5))
        density=Beta(self.beta.concentration1[self.batch,mode],self.beta.concentration0[self.batch,mode]).log_prob(unit)-span.log()
        return self.category.log_prob(mode)+torch.where(active,density,torch.zeros_like(density)).sum(dim=-1)

    def entropy(self):
        parameter_entropy=torch.where(self.active,self.beta.entropy()+self.span.log(),torch.zeros_like(self.span)).sum(dim=-1)
        return self.category.entropy()+(self.category.probs*parameter_entropy).sum(dim=-1)

    @staticmethod
    def named_request(mode,parameters):
        if type(mode) is not int or not 0<=mode<len(MODES) or len(parameters)!=WIDTH:
            raise ValueError('One declared branch and padded parameters required')
        values={name:float(parameters[j]) for j,name in enumerate(PARAMETERS[mode])}
        if not all(math.isfinite(v) for v in values.values()):raise ValueError('Finite named parameters required')
        return dict(mode=MODES[mode],skill=MODE_SKILLS[mode],parameters=values)


def ppo_surrogate_loss(new_log_probability,old_log_probability,advantage,clip=.2):
    if (not new_log_probability.numel() or new_log_probability.shape!=old_log_probability.shape or advantage.shape!=new_log_probability.shape
        or any(not x.dtype.is_floating_point or x.device!=new_log_probability.device for x in (new_log_probability,old_log_probability,advantage))
        or not 0<clip<1 or any(not torch.isfinite(x).all() for x in (new_log_probability,old_log_probability,advantage))):
        raise ValueError('Matched finite PPO terms and clipping fraction required')
    ratio=(new_log_probability-old_log_probability.detach()).exp()
    if not torch.isfinite(ratio).all():raise ValueError('PPO likelihood ratio overflow;reject update')
    return -torch.minimum(ratio*advantage.detach(),ratio.clamp(1-clip,1+clip)*advantage.detach()).mean()
