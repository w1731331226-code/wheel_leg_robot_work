"""Parameterised high-level PPO; current data adapter admits development ground episodes only.

No simulator or low-level control is called. Full-library training needs its own
qualified collector contract; the current explicit development path cannot grant it.
"""
from copy import deepcopy
import math
import numpy as np
import torch
from wheelleg_warp.autonomy import high_level_actions as action,high_level_time as clock
from wheelleg_warp.autonomy import high_level_collector as collect,high_level_network as net
from wheelleg_warp.autonomy import high_level_request_gate as gate

def _distribution(heads,available,lower,upper,*,stopping=False):
    if ('roll_stop_logits' in heads)!=stopping:raise ValueError('Policy head and action distribution contract disagree')
    if stopping:
        from wheelleg_warp.autonomy.stopping_policy import distribution
        return distribution(heads,available,lower,upper)
    return action.SkillParameterDistribution(heads['skill_logits'],heads['parameter_raw'],available,lower,upper)


def ppo_loss(heads,batch,*,clip=.2,value_clip=.2,value_coef=.5,entropy_coef=.01):
    stopping='roll_stop_sampled' in batch
    if stopping and (batch['roll_stop_sampled'].dtype!=torch.bool or not torch.equal(batch['roll_stop_sampled'],(batch['mode']==0)&(batch['parameters'][:,0]==0))):
        raise ValueError('Stop atom flag must match the sampled Roll request')
    distribution=_distribution(heads,batch['available'],batch['lower'],batch['upper'],stopping=stopping)
    logp=distribution.log_prob(batch['mode'],batch['parameters'])
    return clipped_objective(logp,distribution.entropy(),heads['value'],batch,clip=clip,value_clip=value_clip,
                             value_coef=value_coef,entropy_coef=entropy_coef)


def clipped_objective(logp,entropy,value,batch,*,clip=.2,value_clip=.2,value_coef=.5,entropy_coef=.01):
    if (not 0<clip<1 or not math.isfinite(value_clip) or value_clip<=0
        or not math.isfinite(value_coef) or value_coef<0 or not math.isfinite(entropy_coef) or entropy_coef<0):
        raise ValueError('Finite PPO loss coefficients required')
    old=batch['old_log_probability'].detach();advantage=batch['advantage'].detach()
    old_value=batch['value'].detach();returns=batch['returns'].detach()
    if any(x.shape!=logp.shape or not torch.isfinite(x).all() for x in (old,advantage,old_value,returns,value)):
        raise ValueError('Finite matching PPO value/advantage targets required')
    policy=action.ppo_surrogate_loss(logp,old,advantage,clip)
    clipped=old_value+(value-old_value).clamp(-value_clip,value_clip)
    critic=.5*torch.maximum((value-returns).square(),(clipped-returns).square()).mean()
    entropy=entropy.mean()
    log_ratio=logp-old;ratio=log_ratio.exp()
    loss=policy+value_coef*critic-entropy_coef*entropy
    if not torch.isfinite(loss):raise ValueError('Nonfinite PPO objective')
    stats=dict(policy_loss=policy.detach(),value_loss=critic.detach(),entropy=entropy.detach(),
        approximate_kl=((ratio-1)-log_ratio).mean().detach(),
        clip_fraction=((ratio-1).abs()>clip).float().mean().detach())
    return loss,stats


def _prepare_rollout(model,records,*,gamma,reference_s,trace_lambda,prepared=False,stopping=False):
    """Validate one frozen policy and complete episodes before any parameter update."""
    if not records:raise ValueError('Nonempty finished rollout required')
    policy_id=collect.policy_fingerprint(model)
    encoder=net.public_tensors
    contract=collect.CONTRACT
    if stopping and not prepared:raise ValueError('Stop atom is defined only for the prepared development schema')
    if prepared:
        from wheelleg_warp.autonomy import prepared_policy as policy
        encoder=policy.tensors;contract='prepared_sampled_policy_intervals_v1'
        if stopping:
            from wheelleg_warp.autonomy.stopping_policy import StopPreparedActorCritic,CONTRACT
            if type(model) is not StopPreparedActorCritic:raise ValueError('Stop-prepared model schema required')
            contract=CONTRACT
        elif type(model) is not policy.PreparedActorCritic:raise ValueError('Prepared model schema required')
    for row in records:
        if row['contract']!=contract or row['policy_id']!=policy_id or row['formal_training_eligible'] is not False:
            raise ValueError('Current frozen policy and explicit development data contract required')
        if prepared and (row.get('ppo_likelihood_recorded') is not True or row.get('producer_id')!=policy_id):
            raise ValueError('Actual prepared behavior sampler provenance required')
        if stopping and (type(row.get('roll_stop_sampled')) is not bool or row['roll_stop_sampled']!=(row['mode']==0 and row['parameters'][0]==0)):
            raise ValueError('Explicit stop atom flag must match the original sampled request')
        if row['gamma']!=gamma or row['reference_s']!=reference_s:
            raise ValueError('Stored collection discount must match update discount')
    device=next(model.parameters()).device;images=[];bodies=[];ends=[];end_bodies=[]
    seen=set();previous=None
    for row in records:
        episode=row['episode_id']
        if not isinstance(episode,str) or not episode:raise ValueError('Explicit episode identity required')
        if (type(row['terminated']) is not bool or type(row['truncated']) is not bool
            or (row['terminated'] and row['truncated'])):raise ValueError('Unambiguous boolean episode endpoints required')
        obs=row['observation'];end=row['next_observation']
        for field,expected in [('start_time_s',float(obs['time_s'])),('end_time_s',float(end['time_s']))]:
            if not math.isfinite(row[field]) or abs(row[field]-expected)>1e-8:raise ValueError('Actual observation clocks required')
        if previous is None or previous['terminated'] or previous['truncated']:
            if episode in seen:raise ValueError('Episode identity reused across a reset')
            seen.add(episode)
        else:
            if (episode!=previous['episode_id'] or abs(row['start_time_s']-previous['end_time_s'])>1e-8
                or (not collect.PreparedExecutionCollector._same(obs,previous['next_observation']) if prepared else
                    any(not np.array_equal(obs[k],previous['next_observation'][k]) for k in collect.OBSERVATION_KEYS))):
                raise ValueError('Continuous observations within an unbroken episode required')
        if prepared:
            limit=row.get('roll_speed_limit_m_s',.1)
            if previous is not None and not (previous['terminated'] or previous['truncated']) and limit!=previous.get('roll_speed_limit_m_s',.1):
                raise ValueError('Roll speed domain changed inside an episode')
            available,lower,upper=policy.shared_domain(obs,roll_speed_limit_m_s=limit)
            if stopping:
                from wheelleg_warp.autonomy.stopping_policy import task_modes
                task_mask=task_modes(row.get('task_mode_mask'))
                if previous is not None and not (previous['terminated'] or previous['truncated']) and not np.array_equal(task_mask,task_modes(previous.get('task_mode_mask'))):
                    raise ValueError('Task-mode domain changed inside an episode')
                available &= task_mask
            if not np.array_equal(lower,row['lower']) or not np.array_equal(upper,row['upper']):
                raise ValueError('Prepared fixed-template bounds changed')
        else:available=gate.available_modes(obs,np.asarray(row['declared_mode_mask']))
        stored=np.asarray(row['available'])
        if stored.dtype!=np.bool_ or not np.array_equal(available,stored):raise ValueError('Sampling-time permissions changed')
        if type(row['mode']) is not int or row['request']!=(policy.named_request(row['mode'],row['parameters']) if prepared else action.SkillParameterDistribution.named_request(row['mode'],row['parameters'])):
            raise ValueError('Keep the sampled request,not its accepted/executed replacement')
        durations=torch.tensor(row['tick_durations_s'],dtype=torch.float64)
        reward=clock.discounted_rate_return(torch.tensor(row['reward_rates'],dtype=torch.float64),durations,
            gamma=gamma,reference_s=reference_s,terminal_bonus=row['terminal_bonus'])
        if (not math.isfinite(row['duration_s']) or row['duration_s']<=0
            or abs(row['duration_s']-float(durations.sum()))>1e-8
            or abs(row['end_time_s']-row['start_time_s']-row['duration_s'])>1e-8
            or not math.isclose(float(reward),row['discounted_reward'],abs_tol=1e-9,rel_tol=1e-9)):
            raise ValueError('Actual executed durations and time-discounted rewards required')
        if row['next_value']!=(0. if row['terminated'] else row['endpoint_value']):
            raise ValueError('Termination zeroes bootstrap;truncation uses actual endpoint value')
        image,body=encoder(obs,device=device);next_image,next_body=encoder(end,device=device)
        images.append(image);bodies.append(body);ends.append(next_image);end_bodies.append(next_body)
        previous=row
    if not (records[-1]['terminated'] or records[-1]['truncated']):raise ValueError('Rollout needs an explicit end observation')
    floats=lambda key:torch.as_tensor(np.asarray([r[key] for r in records]),device=device,dtype=torch.float32)
    batch=dict(image=torch.stack(images),body=torch.stack(bodies),
        mode=torch.tensor([r['mode'] for r in records],device=device,dtype=torch.long),
        parameters=floats('parameters'),lower=floats('lower'),upper=floats('upper'),
        available=torch.tensor(np.stack([r['available'] for r in records]),device=device,dtype=torch.bool),
        old_log_probability=floats('old_log_probability'),value=floats('value'))
    if stopping:batch['roll_stop_sampled']=torch.tensor([r['roll_stop_sampled'] for r in records],device=device,dtype=torch.bool)
    with torch.no_grad():
        # Same frozen actor; small chunks limit public-map memory during validation.
        logps=[];values=[];end_values=[]
        for i in range(0,len(records),4):
            sl=slice(i,i+4);heads=model(batch['image'][sl],batch['body'][sl])
            d=_distribution(heads,batch['available'][sl],batch['lower'][sl],batch['upper'][sl],stopping=stopping)
            logps.append(d.log_prob(batch['mode'][sl],batch['parameters'][sl]));values.append(heads['value'])
            end_values.append(model(torch.stack(ends[i:i+4]),torch.stack(end_bodies[i:i+4]))['value'])
        for actual,stored in [(torch.cat(logps),batch['old_log_probability']),(torch.cat(values),batch['value']),(torch.cat(end_values),floats('endpoint_value'))]:
            if not torch.isfinite(stored).all() or not torch.allclose(actual,stored,atol=2e-5,rtol=2e-5):
                raise ValueError('Frozen policy likelihood/value provenance mismatch')
    terms=[torch.tensor([[r[k]] for r in records],dtype=torch.float64) for k in ('discounted_reward','value','next_value','duration_s')]
    flags=[torch.tensor([[r[k]] for r in records],dtype=torch.bool) for k in ('terminated','truncated')]
    advantage,returns=clock.duration_gae(*terms,*flags,gamma=gamma,trace_lambda=trace_lambda,reference_s=reference_s)
    raw_advantage=advantage[:,0]
    batch['advantage']=((raw_advantage-raw_advantage.mean())/(raw_advantage.std(unbiased=False)+1e-8)).to(device=device,dtype=torch.float32)
    batch['returns']=returns[:,0].to(device=device,dtype=torch.float32)
    return batch,dict(policy_id=policy_id,episodes=len(seen),rows=len(records),
        advantages=raw_advantage.tolist(),returns=returns[:,0].tolist(),formal_training_eligible=False)


def prepare_rollout(model,records,*,gamma,reference_s,trace_lambda):
    return _prepare_rollout(model,records,gamma=gamma,reference_s=reference_s,trace_lambda=trace_lambda)


def prepare_prepared_rollout(model,records,*,gamma,reference_s,trace_lambda):
    return _prepare_rollout(model,records,gamma=gamma,reference_s=reference_s,trace_lambda=trace_lambda,prepared=True)


class DevelopmentPPO:
    """Persistent Adam state, explicit on-policy provenance and atomic failed updates."""
    model_type=net.PublicActorCritic
    prepare_records=staticmethod(prepare_rollout)

    def __init__(self,model,*,development=False,learning_rate=3e-4,epochs=2,minibatch_size=4,
                 clip=.2,value_clip=.2,value_coef=.5,entropy_coef=.01,max_grad_norm=.5,target_kl=.02,seed=68):
        if development is not True or type(model) is not self.model_type:
            raise ValueError('Only explicit high-level public-network development updates are implemented')
        if (type(epochs) is not int or epochs<1 or type(minibatch_size) is not int or minibatch_size<1 or type(seed) is not int
            or any(not math.isfinite(x) or x<=0 for x in (learning_rate,max_grad_norm,target_kl,value_clip))
            or not 0<clip<1 or any(not math.isfinite(x) or x<0 for x in (value_coef,entropy_coef))
            or any(p.dtype!=torch.float32 or not p.requires_grad for p in model.parameters())):
            raise ValueError('Valid finite update settings and trainable float32 public network required')
        self.model=model;self.optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate)
        self.generator=torch.Generator(device='cpu').manual_seed(seed)
        self.epochs=epochs;self.minibatch_size=minibatch_size;self.max_grad_norm=max_grad_norm;self.target_kl=target_kl
        self.loss_settings=dict(clip=clip,value_clip=value_clip,value_coef=value_coef,entropy_coef=entropy_coef)
        self.total_steps=0

    def update(self,records,*,gamma,reference_s,trace_lambda=.95):
        was_training=self.model.training;self.model.eval()
        model_before=deepcopy(self.model.state_dict());optimizer_before=deepcopy(self.optimizer.state_dict())
        rng_before=self.generator.get_state();steps_before=self.total_steps
        try:
            batch,provenance=self.prepare_records(self.model,records,gamma=gamma,reference_s=reference_s,trace_lambda=trace_lambda)
            metrics=[];stopped=False;n=len(records)
            for epoch in range(self.epochs):
                order=torch.randperm(n,generator=self.generator)
                for start in range(0,n,self.minibatch_size):
                    index=order[start:start+self.minibatch_size].to(batch['image'].device)
                    small={k:v[index] for k,v in batch.items()}
                    heads=self.model(small['image'],small['body']);loss,stats=ppo_loss(heads,small,**self.loss_settings)
                    if float(stats['approximate_kl'])>1.5*self.target_kl:
                        stopped=True;break
                    self.optimizer.zero_grad(set_to_none=True);loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),self.max_grad_norm,error_if_nonfinite=True)
                    self.optimizer.step()
                    if any(not torch.isfinite(p).all() for p in self.model.parameters()):raise FloatingPointError('Nonfinite updated policy')
                    self.total_steps+=1
                    metrics.append(dict(epoch=epoch,rows=len(index),loss=float(loss.detach()),gradient_norm_before_clip=float(norm),
                        **{k:float(v) for k,v in stats.items()}))
                if stopped:break
            return dict(**provenance,new_policy_id=collect.policy_fingerprint(self.model),optimizer_steps=self.total_steps-steps_before,
                cumulative_optimizer_steps=self.total_steps,early_stopped=stopped,minibatches=metrics,
                gamma=gamma,reference_s=reference_s,trace_lambda=trace_lambda)
        except Exception:
            self.model.load_state_dict(model_before);self.optimizer.load_state_dict(optimizer_before)
            self.generator.set_state(rng_before);self.total_steps=steps_before;self.optimizer.zero_grad(set_to_none=True)
            raise
        finally:self.model.train(was_training)


from wheelleg_warp.autonomy.prepared_policy import PreparedActorCritic


class PreparedDevelopmentPPO(DevelopmentPPO):
    """Same optimizer/rollback, explicit prepared-data adapter; development only."""
    model_type=PreparedActorCritic
    prepare_records=staticmethod(prepare_prepared_rollout)


def prepare_stop_rollout(model,records,*,gamma,reference_s,trace_lambda):
    return _prepare_rollout(model,records,gamma=gamma,reference_s=reference_s,trace_lambda=trace_lambda,prepared=True,stopping=True)


from wheelleg_warp.autonomy.stopping_policy import StopPreparedActorCritic


class StopPreparedDevelopmentPPO(DevelopmentPPO):
    model_type=StopPreparedActorCritic
    prepare_records=staticmethod(prepare_stop_rollout)
