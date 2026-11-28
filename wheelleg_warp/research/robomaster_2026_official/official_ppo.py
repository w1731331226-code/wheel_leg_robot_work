"""PPO adapter for official, policy-owned decisions and their physical durations."""
import json
import numpy as np
import torch

from wheelleg_warp.autonomy.high_level_ppo import clipped_objective
from wheelleg_warp.autonomy.high_level_time import duration_gae
from wheelleg_warp.autonomy.multiskill_reward import DEFAULT
from .policy_sampling import (MODES, THRESHOLD_LOWER, THRESHOLD_WIDTHS, THRESHOLD_RULE,
                              PLATFORM_TAKEOFF_LOWER_M, PLATFORM_TAKEOFF_WIDTH_M,
                              mode_distribution, rolling_distribution, weights_hash)


def action_batch(rows, device):
    mode = torch.tensor([r['mode_index'] for r in rows], device=device)
    allowed = torch.tensor([r['allowed'] for r in rows], dtype=torch.bool, device=device)
    if any(MODES[r['mode_index']] != r['request'] or (r['mode_index'] < 3) != ('speed_m_s' in r)
           for r in rows) or not allowed.gather(1, mode[:, None]).all():
        raise ValueError('Official sampled skill and conditional motion required')
    def pairs(fields):
        return torch.tensor([[r[k] for k in fields] if r['mode_index'] < 3 else [0., 0.]
                             for r in rows], dtype=torch.float64, device=device)
    cap = pairs(('speed_limit_m_s', 'yaw_limit_rad_s'))
    lower = torch.stack((torch.zeros_like(cap[:, 0]), -cap[:, 1]), dim=1)
    widths = torch.stack((cap[:, 0], 2*cap[:, 1]), dim=1)
    proposal = pairs(('proposal_speed_m_s', 'proposal_yaw_rad_s'))
    motion = pairs(('speed_m_s', 'yaw_rad_s'))
    policy_led = torch.tensor([r.get('policy_led',False) for r in rows],dtype=torch.bool,device=device)
    for i,r in enumerate(rows):
        if 'runup_accel_m_s2' in r:
            lower[i] = lower.new_tensor(THRESHOLD_LOWER[:2])
            widths[i] = widths.new_tensor(THRESHOLD_WIDTHS[:2])
            proposal[i] = proposal.new_tensor(THRESHOLD_RULE[:2])
            motion[i] = motion.new_tensor([r['runup_accel_m_s2'],r['straighten_distance_m']])
        elif r.get('motion_lower_m_s',0.):
            lower[i,0] = r['motion_lower_m_s']
            widths[i,0] -= r['motion_lower_m_s']
    return dict(mode=mode, available=allowed, lower=lower, widths=widths, policy_led=policy_led,
                runup_used=torch.tensor(['runup_accel_m_s2' in r for r in rows],device=device),
                platform_head_scale=torch.tensor([r.get('platform_head_scale',1.) for r in rows],
                                                 dtype=torch.float64,device=device),
                straighten_distance_head_scale=torch.tensor([r.get('straighten_distance_head_scale',1.) for r in rows],
                                                            dtype=torch.float64,device=device),
                jump_pace=torch.tensor([r.get('jump_pace_scale',-1.) for r in rows],dtype=torch.float64,device=device),
                jump_pace_lower=torch.tensor([r.get('jump_pace_lower',.9) for r in rows],dtype=torch.float64,device=device),
                jump_pace_width=torch.tensor([r.get('jump_pace_width',.2) for r in rows],dtype=torch.float64,device=device),
                jump_pace_proposal=torch.tensor([r.get('jump_pace_proposal',1.) for r in rows],dtype=torch.float64,device=device),
                takeoff_distance=torch.tensor([r.get('takeoff_distance_m',-1.) for r in rows],dtype=torch.float64,device=device),
                takeoff_distance_proposal=torch.tensor([r.get('takeoff_distance_proposal_m',.31) for r in rows],dtype=torch.float64,device=device),
                straighten_rate=torch.tensor([r.get('straighten_rate_rad_s',-1.) for r in rows],dtype=torch.float64,device=device),
                straighten_rate_lower=torch.tensor([r.get('straighten_rate_lower',.35) for r in rows],dtype=torch.float64,device=device),
                straighten_rate_width=torch.tensor([r.get('straighten_rate_width',.85) for r in rows],dtype=torch.float64,device=device),
                straighten_rate_proposal=torch.tensor([r.get('straighten_rate_proposal',.70) for r in rows],dtype=torch.float64,device=device),
                speed_head_scale=torch.tensor([r.get('speed_head_scale',1.) for r in rows],dtype=torch.float64,device=device),
                tracker_owned=torch.tensor([r.get('tracker_owned',False) for r in rows],device=device),
                route_choice=torch.tensor([r.get('drive_off',-1) for r in rows],dtype=torch.float64,device=device),
                route_prior=torch.tensor([r.get('route_length_log_ratio',0.) for r in rows],dtype=torch.float64,device=device),
                proposal=proposal, motion=motion,
                old_log_probability=torch.tensor([r['log_probability'] for r in rows], dtype=torch.float64, device=device))


def likelihood(heads, batch):
    mode = batch['mode']
    modes = mode_distribution(heads['skill_logits'], batch['available'])
    mode_logp = modes.log_prob(mode)
    joint = mode_logp.double().clone()
    conditional_entropy = torch.zeros_like(joint)
    for led in (False, True):
        use = ~batch['tracker_owned'] & (batch['policy_led']==led) & ((mode<3) | batch['runup_used'])
        if use.any():
            raw = heads['parameter_raw'][use, mode[use], :2].clone()
            raw[:,0] /= batch['platform_head_scale'][use,None]
            raw[:,1] /= batch['straighten_distance_head_scale'][use,None]
            widths = batch['widths'][use]
            dist = rolling_distribution(raw, batch['proposal'][use], batch['lower'][use], widths, policy_led=led)
            joint[use] += dist.log_prob(batch['motion'][use])
            conditional_entropy[use] = (dist.base_dist.base_dist.entropy() + widths.log()).sum(-1)
    # Older threshold samples only drew acceleration and distance.
    rate_used=batch['straighten_rate']>=0.
    if rate_used.any():
        raw=heads['parameter_raw'][rate_used,mode[rate_used],2:3]
        rate=batch['straighten_rate'][rate_used,None]
        lower=batch['straighten_rate_lower'][rate_used,None]
        width=batch['straighten_rate_width'][rate_used,None]
        proposal=batch['straighten_rate_proposal'][rate_used,None]
        dist=rolling_distribution(raw,proposal,lower,width,policy_led=True)
        joint[rate_used]+=dist.log_prob(rate)
        conditional_entropy[rate_used]+=(dist.base_dist.base_dist.entropy()+width.log()).sum(-1)
    paced=batch['jump_pace']>=0.
    if paced.any():
        raw=heads['parameter_raw'][paced,mode[paced],3:4].double()/batch['platform_head_scale'][paced,None,None]
        lower=batch['jump_pace_lower'][paced,None]
        width=batch['jump_pace_width'][paced,None]
        proposal=batch['jump_pace_proposal'][paced,None]
        dist=rolling_distribution(raw,proposal,lower,width,policy_led=True)
        joint[paced]+=dist.log_prob(batch['jump_pace'][paced,None])
        conditional_entropy[paced]+=(dist.base_dist.base_dist.entropy()+width.log()).sum(-1)
    distance_used=batch['takeoff_distance']>=0.
    if distance_used.any():
        raw=heads['parameter_raw'][distance_used,mode[distance_used],4:5].double()/batch['platform_head_scale'][distance_used,None,None]
        lower=raw.new_tensor([PLATFORM_TAKEOFF_LOWER_M])
        width=raw.new_tensor([PLATFORM_TAKEOFF_WIDTH_M])
        proposal=batch['takeoff_distance_proposal'][distance_used,None]
        dist=rolling_distribution(raw,proposal,lower,width,policy_led=True)
        joint[distance_used]+=dist.log_prob(batch['takeoff_distance'][distance_used,None])
        conditional_entropy[distance_used]+=(dist.base_dist.base_dist.entropy()+width.log()).sum(-1)
    speed_only = batch['tracker_owned'] & (batch['widths'][:,0]>0.)
    if speed_only.any():
        raw = heads['parameter_raw'][speed_only,mode[speed_only],:1]
        raw = raw/batch['speed_head_scale'][speed_only,None,None].to(raw.dtype)
        widths = batch['widths'][speed_only,:1]
        dist = rolling_distribution(raw,batch['proposal'][speed_only,:1],batch['lower'][speed_only,:1],
                                    widths,policy_led=True)
        joint[speed_only] += dist.log_prob(batch['motion'][speed_only,:1])
        conditional_entropy[speed_only] = (dist.base_dist.base_dist.entropy()+widths.log()).sum(-1)
    route = batch['route_choice']>=0.
    if route.any():
        head = heads['parameter_raw'][route,mode[route],1].double()
        dist = torch.distributions.Bernoulli(logits=head[:,0]-head[:,1]+batch['route_prior'][route])
        joint[route] += dist.log_prob(batch['route_choice'][route])
        conditional_entropy[route] += dist.entropy()
    return joint, mode_logp, modes.entropy(), conditional_entropy


def ppo_loss(heads, batch, **settings):
    joint, mode_logp, categorical_entropy, conditional_entropy = likelihood(heads, batch)
    # Only the sampled mode has a recorded route proposal. Weight its analytic
    # motion entropy by the current / behaviour mode probability.
    entropy = categorical_entropy + (mode_logp-batch['old_mode_logp']).exp()*conditional_entropy
    loss, stats = clipped_objective(joint, entropy, heads['value'], batch, **settings)
    stats['ratio'] = (joint.detach()-batch['old_log_probability']).exp()
    return loss, stats


def advantages(rows, values, *, terminated, truncated, endpoint_value=None):
    if terminated == truncated or truncated != (endpoint_value is not None):
        raise ValueError('Use zero continuation for termination and the observed endpoint value for truncation')
    device = values.device
    durations = values.new_tensor([r['duration_s'] for r in rows])
    rewards = values.new_tensor([r['reward'] for r in rows])
    next_values = torch.cat((values[1:], values.new_tensor([0. if terminated else endpoint_value])))
    terms = torch.zeros(len(rows), dtype=torch.bool, device=device)
    cuts = torch.zeros_like(terms)
    terms[-1], cuts[-1] = terminated, truncated
    raw, targets = duration_gae(rewards[:,None], values[:,None], next_values[:,None], durations[:,None],
                                terms[:,None], cuts[:,None], gamma=DEFAULT.gamma,
                                trace_lambda=DEFAULT.trace_lambda, reference_s=DEFAULT.reference_s, allow_instant_endpoint=True)
    return raw[:,0], targets[:,0], next_values


@torch.no_grad()
def prepare_rollout(actor, rows, inputs, policy_id, *, terminated, truncated, endpoint=None):
    """One contiguous episode. A truncation requires its timestamped pre-reset observation."""
    if not rows or weights_hash(actor) != policy_id:
        raise ValueError('Original rollout and its behaviour policy required')
    times = np.array([r['time_s'] for r in rows])
    durations = np.array([r['duration_s'] for r in rows])
    if not np.allclose(np.diff(times), durations[:-1], rtol=0., atol=1e-8):
        raise ValueError('Decision clocks must be contiguous')
    if any(r['reward_components']['terminated'] or r['reward_components']['truncated'] for r in rows[:-1]):
        raise ValueError('An episode boundary occurs before the last decision')
    last = rows[-1]['reward_components']
    if (terminated,truncated) != (last['terminated'],last['truncated']) or truncated != (endpoint is not None):
        raise ValueError('Recorded outcome and endpoint do not match')
    device = next(actor.parameters()).device
    batch = action_batch(rows, device)
    for key in ('image', 'body'):
        batch[key] = torch.as_tensor(np.stack([inputs[f'{i:05d}_{key}'] for i in range(len(rows))]), device=device)
    values, mode_logps = [], []
    for i in range(0, len(rows), 8):
        sl = slice(i, i+8)
        part = {k:v[sl] for k,v in batch.items()}
        heads = actor(part['image'], part['body'])
        joint, mode_logp, _, _ = likelihood(heads, part)
        torch.testing.assert_close(joint, part['old_log_probability'], rtol=0., atol=1e-5)
        values.append(heads['value'])
        mode_logps.append(mode_logp)
    old_values = torch.tensor([r['value'] for r in rows], dtype=torch.float64, device=device)
    # Replaying FP32 single-sample inference in batches changes rounding as values grow.
    torch.testing.assert_close(torch.cat(values).double(), old_values, atol=1e-6, rtol=1e-6)
    endpoint_value = None
    if truncated:
        stamp, image, body = endpoint
        if not np.isclose(stamp, times[-1]+durations[-1], rtol=0., atol=1e-8):
            raise ValueError('Truncation observation must be at the end of the final interval')
        endpoint_value = actor(torch.as_tensor(image,device=device)[None],torch.as_tensor(body,device=device)[None])['value'].item()
    raw, returns, next_values = advantages(rows,old_values,terminated=terminated,truncated=truncated,endpoint_value=endpoint_value)
    batch.update(old_mode_logp=torch.cat(mode_logps), value=old_values, returns=returns,
                 advantage=(raw-raw.mean())/(raw.std(unbiased=False)+1e-8))
    return batch, raw, next_values

def prepare_episode_files(actor, directory):
    """Read a collected episode using the endpoint saved before its physical world was reset."""
    info = json.loads((directory/'report.json').read_text())['policy_sampling']
    if tuple(info['modes']) != MODES or info['schema'] != 'official_forward_skill_sampling_v1':
        raise ValueError('Incompatible official policy schema')
    rows = json.loads((directory/'policy_samples.json').read_text())
    endpoint = None
    if info['truncated']:
        with np.load(directory/'policy_endpoint.npz',allow_pickle=False) as f:
            if str(f['policy_id']) != info['before_sha256'] or float(f['value']) != info['bootstrap_value']:
                raise ValueError('Endpoint provenance differs from the episode report')
            endpoint = float(f['time_s']), f['image'], f['body']
    with np.load(directory/'policy_inputs.npz',allow_pickle=False) as inputs:
        batch, raw, next_values = prepare_rollout(actor, rows, inputs, info['before_sha256'],
            terminated=info['terminated'], truncated=info['truncated'], endpoint=endpoint)
    torch.testing.assert_close(next_values[-1],next_values.new_tensor(info['bootstrap_value']),rtol=0.,atol=1e-6)
    return batch, raw, next_values
