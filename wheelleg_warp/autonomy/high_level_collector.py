"""Frozen-policy causal interval collection for the current ground development bridge.

No optimizer or formal training admission. A live runner must separately prove
that subsequent observations came from execution, rather than cached replay.
"""
from copy import deepcopy
import hashlib
import math
import numpy as np
import torch
from wheelleg_warp.autonomy import clearance_observation as view, high_level_network as net
from wheelleg_warp.autonomy import high_level_actions as action, high_level_time as clock
from wheelleg_warp.autonomy import high_level_observation as base, ground_high_observation as ground
from wheelleg_warp.autonomy import high_level_request_gate as gate

CONTRACT='frozen_ground_policy_intervals_v0.2_time_contract_development'
OBSERVATION_KEYS=(*base.FEATURE_KEYS,*ground.EXTRA_KEYS,'time_s','contract','base_contract',
                  'ground_contract','space_contract','space_time_s','space_state','space_age_s')


def policy_fingerprint(model):
    digest=hashlib.sha256()
    digest.update((type(model).__module__+'.'+type(model).__qualname__).encode())
    for name,value in sorted(model.state_dict().items()):
        a=value.detach().cpu().contiguous().numpy()
        digest.update(name.encode());digest.update(str(a.dtype).encode());digest.update(str(a.shape).encode());digest.update(a.tobytes())
    return digest.hexdigest()


def observation_copy(features):
    view.checked_view(features)
    return {key:np.asarray(features[key]).copy() for key in OBSERVATION_KEYS}


class GroundPolicyCollector:
    def __init__(self,model,bridge,*,episode_id,mode_mask,lower,upper,gamma=.99,reference_s=.1):
        if not isinstance(episode_id,str) or not episode_id or not 0<gamma<=1 or not math.isfinite(reference_s) or reference_s<=0:
            raise ValueError('Explicit episode identity and finite time-discount contract required')
        mask=np.asarray(mode_mask);lo=np.asarray(lower,dtype=np.float32);hi=np.asarray(upper,dtype=np.float32)
        if (mask.shape!=(6,) or mask.dtype!=np.bool_ or not mask.any() or mask[2:].any()
            or lo.shape!=(6,action.WIDTH) or hi.shape!=lo.shape or not np.isfinite(lo).all()
            or not np.isfinite(hi).all() or (hi<lo).any()):
            raise ValueError('Explicit ground-development mode mask and finite ordered parameter bounds required')
        self._model=deepcopy(model).eval()
        self._model.requires_grad_(False)
        self.policy_id=policy_fingerprint(self._model)
        self.device=next(self._model.parameters()).device
        self.bridge=bridge;self.episode_id=episode_id
        self.mask=mask.copy();self.lower=lo.copy();self.upper=hi.copy()
        self.gamma=float(gamma);self.reference_s=float(reference_s)
        self._pending=None;self._records=[];self.closed=False;self.last_end=None
        self._end_event_count=None
        # Validate padding and inactive dimensions before submitting any request.
        self._distribution(torch.zeros((1,6),device=self.device),torch.zeros((1,6,action.WIDTH,2),device=self.device),self.mask)

    def _distribution(self,logits,raw,available):
        return action.SkillParameterDistribution(logits,raw,
            torch.as_tensor(available,device=self.device,dtype=torch.bool)[None],
            torch.as_tensor(self.lower,device=self.device,dtype=logits.dtype)[None],
            torch.as_tensor(self.upper,device=self.device,dtype=logits.dtype)[None])

    def _forward(self,features):
        image,body=net.public_tensors(features,device=self.device)
        with torch.no_grad():return self._model(image[None],body[None])

    @property
    def pending(self):return self._pending is not None

    @property
    def records(self):return deepcopy(self._records)

    def begin(self,features,*,episode_id):
        if self.closed or self.pending or episode_id!=self.episode_id:
            raise ValueError('One active decision per open episode; committed intervals cannot resample')
        observation=observation_copy(features);now=float(observation['time_s'])
        if self.last_end is not None and abs(now-self.last_end)>1e-8:
            raise ValueError('Decisions must continue from the actual preceding end observation clock')
        if self._records and (len(self.bridge.events)!=self._end_event_count or
            any(not np.array_equal(observation[k],self._records[-1]['next_observation'][k]) for k in OBSERVATION_KEYS)):
            raise ValueError('Reset/changed observation or external command between consecutive decisions')
        if observation['formal_mode_admitted'].any():
            raise ValueError('This ground-development collector cannot declare formal skill qualification')
        available=gate.available_modes(observation,self.mask)
        if not available.any():return None
        heads=self._forward(observation);distribution=self._distribution(heads['skill_logits'],heads['parameter_raw'],available)
        mode,parameters=distribution.sample();logp=distribution.log_prob(mode,parameters)
        request=action.SkillParameterDistribution.named_request(int(mode.item()),parameters[0].cpu().numpy())
        event=gate.submit_request(request,observation,self.bridge,now,mode_mask=self.mask,lower=self.lower,upper=self.upper)
        # Executor canonicalization/rejection never replaces the sampled action.
        self._pending=dict(observation=observation,start_time_s=now,last_tick_s=now,
            mode=int(mode.item()),parameters=parameters[0].detach().cpu().numpy().copy(),
            available=available.copy(),declared_mode_mask=self.mask.copy(),lower=self.lower.copy(),upper=self.upper.copy(),
            old_log_probability=float(logp.item()),value=float(heads['value'].item()),
            request=deepcopy(request),admission=deepcopy(event),event_count=len(self.bridge.events),
            reward_rates=[],tick_durations_s=[])
        return deepcopy(event)

    def advance(self,time_s,reward_rate):
        if not self.pending:raise ValueError('No sampled interval to advance')
        now=float(time_s);rate=float(reward_rate);previous=self._pending['last_tick_s']
        if not math.isfinite(now) or now<=previous or not math.isfinite(rate):
            raise ValueError('Finite reward rate and strictly advancing executed clock required')
        self._pending['reward_rates'].append(rate)
        self._pending['tick_durations_s'].append(now-previous)
        self._pending['last_tick_s']=now

    def finish(self,features,*,episode_id,terminated=False,truncated=False,reason='decision_boundary',terminal_bonus=0.):
        if (not self.pending or self.closed or episode_id!=self.episode_id or type(terminated) is not bool
            or type(truncated) is not bool or (terminated and truncated) or not isinstance(reason,str) or not reason
            or not math.isfinite(terminal_bonus)):
            raise ValueError('One same-episode endpoint and unambiguous end flags required')
        observation=observation_copy(features);now=float(observation['time_s']);pending=self._pending
        if not pending['tick_durations_s'] or abs(now-pending['last_tick_s'])>1e-8:
            raise ValueError('Positive executed duration and its actual final observation required; no zero-duration/reset row')
        snapshot=self.bridge.snapshot(now)
        if (not np.array_equal(observation['posture_reference_history'][0],snapshot['reference']) or
            not np.array_equal(observation['request_allowed_modes'],snapshot['request_allowed_modes']) or
            observation['formal_mode_admitted'].any()):
            raise ValueError('Endpoint references/permissions must match the current executor')
        if not (terminated or truncated) and not (self.mask&observation['request_allowed_modes']).any():
            raise ValueError('Committed skill must continue until another decision or an episode boundary')
        if any('request' in event for event in self.bridge.events[pending['event_count']:]):
            raise ValueError('External request during sampled interval; provenance is not a sole-policy execution')
        rates=torch.tensor(pending['reward_rates'],dtype=torch.float64)
        durations=torch.tensor(pending['tick_durations_s'],dtype=torch.float64)
        reward=clock.discounted_rate_return(rates,durations,gamma=self.gamma,reference_s=self.reference_s,terminal_bonus=terminal_bonus)
        endpoint_value=float(self._forward(observation)['value'].item())
        record={k:deepcopy(v) for k,v in pending.items() if k not in ('event_count','last_tick_s')}
        record.update(contract=CONTRACT,episode_id=self.episode_id,policy_id=self.policy_id,
            gamma=self.gamma,reference_s=self.reference_s,
            next_observation=observation,end_time_s=now,duration_s=float(durations.sum()),
            discounted_reward=float(reward),terminal_bonus=float(terminal_bonus),
            next_value=0. if terminated else endpoint_value,endpoint_value=endpoint_value,
            terminated=terminated,truncated=truncated,end_reason=reason,formal_training_eligible=False)
        self._records.append(record);self._pending=None;self.last_end=now;self.closed=terminated or truncated
        self._end_event_count=len(self.bridge.events)
        return dict(index=len(self._records)-1,duration_s=record['duration_s'],terminated=terminated,truncated=truncated)

    def diagnostic_gae(self,*,trace_lambda=.95):
        if self.pending or not self.closed or not self._records:
            raise ValueError('Finish the rollout with an explicit terminal/truncation observation first')
        fields=('discounted_reward','value','next_value','duration_s')
        arrays=[torch.tensor([[r[k]] for r in self._records],dtype=torch.float64) for k in fields]
        flags=[torch.tensor([[r[k]] for r in self._records],dtype=torch.bool) for k in ('terminated','truncated')]
        advantage,returns=clock.duration_gae(*arrays,*flags,gamma=self.gamma,reference_s=self.reference_s,trace_lambda=trace_lambda)
        return dict(advantage=advantage[:,0],returns=returns[:,0],formal_training_eligible=False)

    def assert_formal_training_eligible(self):
        raise ValueError('Ground-development intervals do not qualify the incomplete common skill library for formal PPO')


class PreparedExecutionCollector:
    """Shared request/execution intervals; no invented PPO likelihood or value.

    A rule, planner or policy supplies a named request. These execution records
    alone are not on-policy PPO data; policy provenance must be supplied by its
    actual sampler, not reconstructed from the executed command.
    """
    def __init__(self,interface,*,episode_id,producer_id,gamma=.99,reference_s=.1):
        if (not isinstance(episode_id,str) or not episode_id or not isinstance(producer_id,str) or not producer_id
            or not 0<gamma<=1 or not math.isfinite(reference_s) or reference_s<=0):
            raise ValueError('Explicit episode/producer and valid discount required')
        self.interface=interface;self.episode_id=episode_id;self.producer_id=producer_id
        self.gamma=gamma;self.reference_s=reference_s;self._pending=None;self._records=[];self.closed=False
        self._last_event_counts=None

    @staticmethod
    def _same(a,b):
        if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(PreparedExecutionCollector._same(a[k],b[k]) for k in a)
        if isinstance(a,np.ndarray) or isinstance(b,np.ndarray):return np.array_equal(a,b)
        return a==b

    def _observation(self,features,state):
        from wheelleg_warp.autonomy import prepared_skill_interface as prepared
        prepared.checked_spatial(features)
        actual=self.interface.snapshot(state,float(features['time_s']))
        actual.pop('projection')
        if not self._same(features['execution_snapshot'],actual):raise ValueError('Stale or altered executor snapshot')
        keys=(*base.FEATURE_KEYS,'time_s','contract','execution_snapshot','prepared_reference_history',
              'prepared_reference_available','space_contract','space_time_s','space_state','space_age_s')
        return {k:deepcopy(features[k]) for k in keys}

    @property
    def records(self):return deepcopy(self._records)

    def begin(self,request,features,state,*,episode_id):
        if self.closed or self._pending is not None or episode_id!=self.episode_id:
            raise ValueError('One active interval in the same open episode required')
        obs=self._observation(features,state);snap=obs['execution_snapshot']
        if not snap['request_allowed_modes'].any():raise ValueError('Committed or failed executor cannot resample')
        if self._records and not self._same(obs,self._records[-1]['next_observation']):
            raise ValueError('Consecutive decisions require the actual preceding endpoint')
        e=self.interface.executor;now=float(obs['time_s'])
        if self._last_event_counts is not None and self._last_event_counts!=(len(e.events),len(e._ground.events)):
            raise ValueError('External request/event between consecutive decisions')
        event=self.interface.request(request,state,now)
        self._pending=dict(observation=obs,request=deepcopy(request),admission=deepcopy(event),start_time_s=now,
            last_tick_s=now,reward_rates=[],tick_durations_s=[],event_index=len(e.events),ground_event_index=len(e._ground.events))
        return deepcopy(event)

    def advance(self,time_s,reward_rate):
        if self._pending is None:raise ValueError('No active execution interval')
        previous=self._pending['last_tick_s'];now=float(time_s);rate=float(reward_rate)
        if not math.isfinite(now) or now<=previous or not math.isfinite(rate):raise ValueError('Strictly advancing time and finite reward rate required')
        self._pending['tick_durations_s'].append(now-previous);self._pending['reward_rates'].append(rate);self._pending['last_tick_s']=now

    def finish(self,features,state,*,episode_id,terminated=False,truncated=False,terminal_bonus=0.):
        if (self._pending is None or episode_id!=self.episode_id or type(terminated) is not bool or type(truncated) is not bool
            or (terminated and truncated) or not math.isfinite(terminal_bonus)):
            raise ValueError('Same active episode and unambiguous endpoint required')
        obs=self._observation(features,state);p=self._pending;now=float(obs['time_s']);e=self.interface.executor
        if not p['tick_durations_s'] or abs(now-p['last_tick_s'])>1e-8:raise ValueError('Actual positive-duration endpoint required')
        if not (terminated or truncated) and not obs['execution_snapshot']['request_allowed_modes'].any():
            raise ValueError('Continue through commitment until a new decision or episode boundary')
        if (any(x.get('event')=='jump_requested' for x in e.events[p['event_index']:])
            or any('request' in x for x in e._ground.events[p['ground_event_index']:])):
            raise ValueError('External request during the recorded interval')
        duration=torch.tensor(p['tick_durations_s'],dtype=torch.float64);rates=torch.tensor(p['reward_rates'],dtype=torch.float64)
        reward=clock.discounted_rate_return(rates,duration,gamma=self.gamma,reference_s=self.reference_s,terminal_bonus=terminal_bonus)
        row={k:deepcopy(v) for k,v in p.items() if k not in ('event_index','ground_event_index','last_tick_s')}
        row.update(contract='prepared_spatial_execution_interval_v1',episode_id=self.episode_id,producer_id=self.producer_id,
            next_observation=obs,end_time_s=now,duration_s=float(duration.sum()),discounted_reward=float(reward),
            gamma=self.gamma,reference_s=self.reference_s,terminated=terminated,truncated=truncated,
            terminal_bonus=float(terminal_bonus),formal_training_eligible=False,ppo_likelihood_recorded=False)
        self._records.append(row);self._pending=None;self.closed=terminated or truncated
        self._last_event_counts=(len(e.events),len(e._ground.events))
        return dict(duration_s=row['duration_s'],terminated=terminated,truncated=truncated)
