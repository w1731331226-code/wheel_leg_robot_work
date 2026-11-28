"""Frozen public-observation policy for the official classical skill executor."""
import hashlib
import json
import zipfile
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import torch
from torch.distributions import AffineTransform, Beta, Categorical, Independent, TransformedDistribution

from wheelleg_warp.autonomy import multiskill_policy as policy
from wheelleg_warp.autonomy.multiskill_observation import PublicMultiSkillObservation, runtime_execution
from wheelleg_warp.autonomy.multiskill_outcome import completed_report_outcome, execution_outcome
from wheelleg_warp.autonomy.multiskill_reward import FullRouteReward, RewardContract, DEFAULT

MODES = ('Roll', 'PrepareRolling', 'CrouchRolling', 'JumpThreshold', 'JumpManual', 'JumpPlatform', 'JumpFly')
JUMPS = dict(highland_low_threshold_navigation=3, manual_flat_jump=4,
             raised_road_platform_navigation=5, official_fly_ramp_navigation=6)


def mode_distribution(logits, allowed):
    if not allowed.any(dim=-1).all():
        raise ValueError('At least one admitted official skill is required')
    return Categorical(logits=logits.masked_fill(~allowed, -torch.inf))


def rolling_distribution(raw, proposal, lower, widths, *, policy_led=False):
    # Coordinates and the density Jacobian both use physical m/s and rad/s.
    centre = ((proposal-lower)/widths).clamp(0., 1.)
    if policy_led:
        # Move the distribution mean in both directions even near a rule limit.
        shift = 2.5*torch.tanh(raw[...,0]-raw[...,1])
        centre = torch.sigmoid(torch.logit(.05+.90*centre)+shift)
        shapes = 1 + 28*torch.stack((centre, 1-centre), dim=-1)
    else:
        mass = 48 * torch.stack((centre, 1-centre), dim=-1)
        shapes = 1 + torch.nn.functional.softplus(raw) + mass
    unit = Beta(shapes[..., 0], shapes[..., 1])
    return Independent(TransformedDistribution(unit, [AffineTransform(lower, widths)]), 1)


def weights_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# Runup acceleration, straightening distance, and turn rate at 10 degrees of heading error.
THRESHOLD_LOWER = (.8, .35, .60)
THRESHOLD_WIDTHS = (.7, .85, .60)
THRESHOLD_RULE = (1.5, .60, 1.0)
PLATFORM_TAKEOFF_LOWER_M = .22
PLATFORM_TAKEOFF_WIDTH_M = .18
PLATFORM_TAKEOFF_PROPOSAL_M = .22
VERIFIED_JUMP_BONUS = 6.


class OfficialSampler:
    def __init__(self, out, seed, *, actor=None, policy_led=False, tracker_owned=False, speed_head_scale=1., reward_contract=None):
        if not 0. < speed_head_scale < float("inf"):
            raise ValueError("Finite positive speed-head scale required")
        self.speed_head_scale = float(speed_head_scale)
        self.reward_contract = DEFAULT if reward_contract is None else RewardContract(**reward_contract)
        torch.set_num_threads(1)
        self.seed = seed
        self.policy_led = policy_led
        self.tracker_owned = tracker_owned
        self.connector_features = {}
        self.out = out
        self.weights_source = 'fresh_initialization' if actor is None else 'session'
        if actor is None:
            torch.manual_seed(seed)
            actor = policy.PublicSkillActorCritic(mapped_route=True).requires_grad_(False)
        self.actor = actor.eval()
        self.endpoint_value = None
        self.initial_hash = weights_hash(self.actor)
        self.history = PublicMultiSkillObservation()
        self.rows = []
        self.journal = (out/'policy_live.jsonl').open('x', buffering=1)
        self.inputs = zipfile.ZipFile(out/'policy_inputs.npz', 'x', compression=zipfile.ZIP_DEFLATED)

    @torch.inference_mode()
    def observation(self, executor, state, goals, waypoint, stamp, prepare, crouch, jump, nominal, *, hold_crouch=False, hold_wave=False, committed=False):
        allowed = np.array([True, prepare, crouch, False, False, False, False], dtype=bool)
        if jump:
            allowed[JUMPS[jump]] = True
        if hold_crouch or hold_wave:
            allowed[:] = False
            allowed[2 if hold_crouch else 1] = True
        if committed:
            allowed[:] = False
        following = min(waypoint + 1, len(goals) - 1)
        status = runtime_execution(executor, state, SimpleNamespace(stage='NAV', owner='JUMP' if committed else 'GROUND'), stamp,
                                   context='moving20', jump_ready=bool(jump))
        packet = self.history.update(executor.global_map.local.frames, executor.estimate, status,
                                     goals[[waypoint, following]], np.array([True, following != waypoint]))
        feedback = dict.fromkeys(policy.FEEDBACK_FIELDS, 0.)
        if self.rows:
            last = self.rows[-1]
            feedback[policy.FEEDBACK_FIELDS[last['mode_index']]] = 1.
            for i, key in enumerate(('speed_m_s', 'yaw_rad_s')):
                feedback['parameter_'+str(i)] = last.get(key, 0.)
            feedback.update(request_present=1., request_accepted=float(last.get('accepted', False)),
                            request_continued=float(last.get('continued', False)),
                            request_rejected=float(last.get('rejected', False)), request_age_s=stamp-last['time_s'])
        plan = dict.fromkeys(policy.PLAN_FIELDS, 0.)
        plan.update(route_known=1., proposal_speed_m_s=nominal)
        plan.update(self.connector_features)
        packet.update(base_contract=packet['contract'], contract=policy.CONTRACT, request_allowed_modes=allowed,
                      request_feedback=list(feedback.values()), planning_features=list(plan.values()))
        image, body = policy.public_tensors(packet)
        return image, body, allowed

    @torch.inference_mode()
    def choose(self, executor, state, goals, waypoint, stamp, prepare, crouch, jump, nominal, yaw_limit, *, hold_crouch=False, hold_wave=False):
        image, body, allowed = self.observation(executor, state, goals, waypoint, stamp, prepare, crouch, jump, nominal,
                                                hold_crouch=hold_crouch, hold_wave=hold_wave)
        return self.choose_encoded(image, body, allowed, stamp, waypoint, yaw_limit, executor.estimate['mapped_terrain_entry'])

    @torch.inference_mode()
    def choose_encoded(self, image, body, allowed, stamp, waypoint, yaw_limit, mapped_entry):
        for key, tensor in (('image', image), ('body', body)):
            with self.inputs.open(f'{len(self.rows):05d}_{key}.npy', 'w') as entry:
                np.lib.format.write_array(entry, tensor.numpy(), allow_pickle=False)
        heads = self.actor(image[None], body[None])
        modes = mode_distribution(heads['skill_logits'][0], torch.tensor(allowed))
        choice = modes.sample()
        i = int(choice)
        self.raw = heads['parameter_raw'][0, i, :5]
        self.rows.append(dict(time_s=stamp, waypoint=int(waypoint), allowed=allowed.tolist(),
                              mode_index=i, request=MODES[i], value=float(heads['value'][0]),
                              log_probability=float(modes.log_prob(choice)), yaw_limit_rad_s=yaw_limit,
                              mapped_entry=mapped_entry.tolist()))
        return MODES[i]

    @torch.inference_mode()
    def motion(self, speed, turn, cap, yaw_limit, *, speed_floor=0.):
        if self.tracker_owned:
            row = self.rows[-1]
            # A roundoff-width interval is a fixed speed, not a continuous density.
            if 0. <= cap-speed_floor <= 1e-9:
                speed_floor = cap
            row.update(tracker_owned=True, policy_led=True, proposal_speed_m_s=float(speed),
                       proposal_yaw_rad_s=float(turn), yaw_rad_s=float(turn), speed_limit_m_s=float(cap),
                       motion_lower_m_s=float(speed_floor))
            if self.speed_head_scale != 1.:
                row['speed_head_scale'] = self.speed_head_scale
            if cap>speed_floor:
                proposal,lower,width = [torch.tensor([x],dtype=torch.float64) for x in (speed,speed_floor,cap-speed_floor)]
                dist = rolling_distribution(self.raw[:1]/self.speed_head_scale,proposal,lower,width,policy_led=True)
                sample = dist.sample()
                row['log_probability'] += float(dist.log_prob(sample))
                speed = float(sample[0])
            else:
                speed = speed_floor
            row['speed_m_s'] = speed
            return speed,turn
        # The route follower supplies a forward/turn prior. The actor can sample the full shared box.
        widths = torch.tensor([cap-speed_floor, 2*yaw_limit], dtype=torch.float64)
        lower = torch.tensor([speed_floor, -yaw_limit], dtype=torch.float64)
        proposal = torch.tensor([speed, turn], dtype=torch.float64)
        distribution = rolling_distribution(self.raw[:2], proposal, lower, widths, policy_led=self.policy_led)
        values = distribution.sample()
        row = self.rows[-1]
        if self.policy_led:
            row.update(policy_led=True, motion_lower_m_s=speed_floor)
        row.update(speed_m_s=float(values[0]), yaw_rad_s=float(values[1]), speed_limit_m_s=cap,
                   proposal_speed_m_s=float(speed), proposal_yaw_rad_s=float(turn))
        row['log_probability'] += float(distribution.log_prob(values))
        return tuple(map(float, values))

    @torch.inference_mode()
    def choose_descent(self, length_log_ratio):
        logits = self.raw[1,0].double()-self.raw[1,1].double()+length_log_ratio
        dist = torch.distributions.Bernoulli(logits=logits)
        action = dist.sample()
        self.rows[-1].update(drive_off=bool(action), route_length_log_ratio=float(length_log_ratio))
        self.rows[-1]['log_probability'] += float(dist.log_prob(action))
        return bool(action)

    @torch.inference_mode()
    def threshold_runup(self):
        lower, widths, proposal = (torch.tensor(x, dtype=torch.float64) for x in
                                   (THRESHOLD_LOWER, THRESHOLD_WIDTHS, THRESHOLD_RULE))
        row = self.rows[-1]
        distance_scale = 5. if row['mode_index'] == 5 else 1.
        raw = self.raw[:3].clone()
        raw[:2] /= distance_scale
        dist = rolling_distribution(raw, proposal, lower, widths, policy_led=True)
        values = dist.sample()
        row.update(policy_led=True, runup_accel_m_s2=float(values[0]), straighten_distance_m=float(values[1]),
                   straighten_rate_rad_s=float(values[2]),straighten_rate_lower=.60,
                   straighten_rate_width=.60,straighten_rate_proposal=1.0,
                   straighten_distance_head_scale=distance_scale,platform_head_scale=distance_scale)
        row['log_probability'] += float(dist.log_prob(values))
        return tuple(map(float, values))

    @torch.inference_mode()
    def jump_pace(self):
        # Relative to the CAD plan, independently of approach acceleration.
        fly=self.rows[-1]['mode_index']==6
        scale=5. if self.rows[-1]['mode_index']==5 else 1.
        raw=self.raw[3:4].double()/scale
        lower,width,proposal=(1.05,.25,1.17) if fly else (.9,.2,1.)
        dist=rolling_distribution(raw,raw.new_tensor([proposal]),raw.new_tensor([lower]),
                                  raw.new_tensor([width]),policy_led=True)
        value=dist.sample()
        self.rows[-1].update(jump_pace_lower=lower,jump_pace_width=width,jump_pace_proposal=proposal,
                             platform_head_scale=scale)
        self.rows[-1]['jump_pace_scale']=float(value[0])
        self.rows[-1]['log_probability']+=float(dist.log_prob(value))
        return float(value[0])

    @torch.inference_mode()
    def platform_takeoff_distance(self):
        raw=self.raw[4:5].double()/5.
        lower=raw.new_tensor([PLATFORM_TAKEOFF_LOWER_M])
        width=raw.new_tensor([PLATFORM_TAKEOFF_WIDTH_M])
        dist=rolling_distribution(raw,raw.new_tensor([PLATFORM_TAKEOFF_PROPOSAL_M]),lower,width,policy_led=True)
        value=dist.sample()
        self.rows[-1]['takeoff_distance_m']=float(value[0])
        self.rows[-1]['takeoff_distance_proposal_m']=PLATFORM_TAKEOFF_PROPOSAL_M
        self.rows[-1]['platform_head_scale']=5.
        self.rows[-1]['log_probability']+=float(dist.log_prob(value))
        return float(value[0])

    @torch.inference_mode()
    def save_endpoint(self, stamp, image, body):
        value = float(self.actor(image[None], body[None])['value'].item())
        with (self.out/'policy_endpoint.npz').open('xb') as f:
            np.savez_compressed(f, time_s=stamp, image=image.cpu().numpy(), body=body.cpu().numpy(),
                                value=value, policy_id=self.initial_hash)
        self.endpoint_value = value
        return value

    def record_execution(self):
        self.journal.write(json.dumps(self.rows[-1], default=lambda x: x.tolist())+"\n")

    def finish(self, out, arrays, endpoint, end_motor_speed, goal, result, write):
        after = weights_hash(self.actor)
        assert after == self.initial_hash
        outcome = completed_report_outcome(result)
        if result['stop_reason'] == 'user_stop':
            outcome = execution_outcome(sampling_cut=True)
        elif result['stop_reason'] == 'administrative_horizon' and result.get('physical_constraints_satisfied') and not result['task_completed']:
            outcome = execution_outcome(sampling_cut=True)
        if outcome.truncated and self.endpoint_value is None:
            raise ValueError('Missing pre-reset observation for a truncated episode')
        total = 0.
        self.inputs.close()
        self.journal.close()
        if self.rows and arrays:
            t = arrays['time']
            positions = np.vstack((arrays['qpos'][:, :2], endpoint.qpos[:2]))
            speeds = np.vstack((arrays['motor_speed'], end_motor_speed))
            dt = np.diff(np.r_[t, float(endpoint.time)])
            torques = arrays['joint_torque']
            work = .5*(np.maximum(torques*speeds[:-1],0)+np.maximum(torques*speeds[1:],0)).sum(axis=1)*dt
            reward = FullRouteReward(float(np.linalg.norm(positions[0]-goal)), self.reward_contract)
            active = execution_outcome()
            last_mode = None
            release=result.get('shelf_hop_release_s') if result['task_completed'] and result.get('shelf_hop_verified') else None
            shelf_credit=next((j for j in range(len(self.rows)-1,-1,-1)
                               if self.rows[j]['request']=='PrepareRolling' and self.rows[j]['time_s']<=release),None) if release is not None else None
            for i, row in enumerate(self.rows):
                a = int(np.searchsorted(t, row['time_s']))
                b = int(np.searchsorted(t, self.rows[i+1]['time_s'])) if i+1 < len(self.rows) else len(t)
                duration = float(dt[a:b].sum())
                end = outcome if i+1 == len(self.rows) else active
                accepted = row.get('accepted', False) or row.get('continued', False)
                switched = accepted and last_mode is not None and row['request'] != last_mode
                if accepted:
                    last_mode = row['request']
                row.update(duration_s=duration, end_reason=end.reason)
                if duration == 0.:
                    # A refused command may coincide exactly with termination.
                    bonus = (reward.contract.success_bonus if end.success else reward.contract.failure_bonus) if end.terminated else 0.
                    row.update(reward=bonus, reward_components=dict(terminal_bonus=bonus, terminated=end.terminated,
                                                                     truncated=end.truncated))
                else:
                    components = reward.tick(duration, np.linalg.norm(positions[b]-goal), float(work[a:b].sum()),
                                             end, accepted_skill_switch=switched)
                    discount = reward.contract.gamma_per_second**duration
                    row.update(reward_components=components, reward=float(
                        -np.expm1(-reward.decay*duration)/reward.decay*components['reward_rate']+
                        discount*components['terminal_bonus']),
                        cmd_speed_range_m_s=[float(f(arrays['cmd_vel'][a:b])) for f in (min,max)],
                        cmd_yaw_range_rad_s=[float(f(arrays['cmd_turn'][a:b])) for f in (min,max)],
                        phases=list(dict.fromkeys(arrays['phase'][a:b].tolist())))
                    verified={'JumpPlatform':'platform_jump_verified','JumpThreshold':'low_threshold_verified',
                              'JumpFly':'fly_ramp_verified'}.get(row['request'])
                    if result['task_completed'] and verified and result.get(verified) and 'JUMP' in row['phases']:
                        row['reward_components']['verified_jump_bonus']=VERIFIED_JUMP_BONUS
                        row['reward']+=discount*VERIFIED_JUMP_BONUS
                if i==shelf_credit:
                    row['reward_components']['verified_shelf_hop_bonus']=VERIFIED_JUMP_BONUS
                    row['reward']+=reward.contract.gamma_per_second**duration*VERIFIED_JUMP_BONUS
                total += reward.contract.gamma_per_second**(row['time_s']-t[0])*row['reward']
        write(out/'policy_samples.json', self.rows)
        return dict(schema='official_forward_skill_sampling_v1', modes=MODES, seed=self.seed,
                    weights=self.weights_source, bootstrap_value=self.endpoint_value if outcome.truncated else 0., before_sha256=self.initial_hash, after_sha256=after,
                    parameter_updates=0, decisions=len(self.rows), discounted_return=float(total),
                    reward_contract=asdict(self.reward_contract),
                    terminated=outcome.terminated, truncated=outcome.truncated, outcome=outcome.reason)
