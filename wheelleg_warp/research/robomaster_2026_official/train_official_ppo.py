"""Train the high-level joint policy with live official-field episodes and classic motor control."""
import argparse
from copy import deepcopy
from dataclasses import asdict
from contextlib import contextmanager
from functools import partial
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import torch

from .official_ppo import ppo_loss, prepare_episode_files
from wheelleg_warp.autonomy.multiskill_reward import RewardContract
from .policy_session import PolicySession
from .policy_sampling import weights_hash
from .goal_planner import GOAL_NAV, HOLDOUT_GOALS, FOCUS_HOLDOUT_GOALS, training_goals
from .run_navigation import (base, execute_route, FLY_UNDERPASS, TWO_JUMP_SEQUENCE, GROUND_SEQUENCE,
                             UNDULATING, UNDERPASS_SEQUENCE, FULL_FIELD, THRESHOLD, THRESHOLD_SEQUENCE)


def write_status(path, payload):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)


@contextmanager
def collision_map(name):
    previous = os.environ.get('WHEELLEG_COLLISION_MAP')
    if name is not None:
        os.environ['WHEELLEG_COLLISION_MAP'] = name
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop('WHEELLEG_COLLISION_MAP', None)
        else:
            os.environ['WHEELLEG_COLLISION_MAP'] = previous


def update_policy(session, directory, result, *, cuda=False, epochs=1, minibatch=None, critical_weight=1):
    batch, _, _ = prepare_episode_files(session.actor, directory)
    # Keep the behaviour actor/RNG on CPU for reproducible sampling. Only the learner moves.
    actor, optimizer = session.actor, session.optimizer
    if cuda:
        actor = deepcopy(actor).to('cuda')
        optimizer = torch.optim.Adam(actor.parameters())
        optimizer.load_state_dict(session.optimizer.state_dict())
    size = len(batch['mode'])
    critical=torch.where(batch['available'][:,[3,5,6]].any(dim=1))[0]
    # Keep rollout likelihoods, returns and advantages frozen across PPO epochs.
    stopped = False
    steps = 0
    norm = 0.
    for _ in range(epochs):
        order = torch.randperm(size) if minibatch is not None else torch.arange(size)
        if critical_weight>1 and len(critical):
            order=torch.cat((order,critical.repeat(critical_weight-1)))
            order=order[torch.randperm(len(order))]
        for indices in order.split(minibatch or size):
            optimizer.zero_grad(set_to_none=True)
            minibatch_kl = 0.
            for sl in indices.split(16):
                part = {k:v[sl].to(next(actor.parameters()).device) for k,v in batch.items()}
                heads = actor(part['image'],part['body'])
                loss, stats = ppo_loss(heads,part)
                minibatch_kl += len(sl)*float(stats['approximate_kl'])
                (loss*(len(sl)/len(indices))).backward()
            if minibatch_kl/len(indices) > .03:
                stopped = True
                break
            norm = torch.nn.utils.clip_grad_norm_(actor.parameters(),.5,error_if_nonfinite=True)
            optimizer.step()
            steps += 1
        if stopped:
            break
    kl = clipped = 0.
    with torch.no_grad():
        for i in range(0, size, 16):
            part = {k:v[i:i+16].to(next(actor.parameters()).device) for k,v in batch.items()}
            _, stats = ppo_loss(actor(part['image'],part['body']),part)
            kl += len(part['mode'])*float(stats['approximate_kl'])
            clipped += int(((stats['ratio']-1).abs()>.2).sum())
    if cuda:
        session.actor.load_state_dict(actor.state_dict())
        session.optimizer.load_state_dict(optimizer.state_dict())
    return dict(learner_device=str(next(actor.parameters()).device),task=result['task'],success=result['task_completed'],return_discounted=result['policy_sampling']['discounted_return'],
                physical_s=result['physical_time_s'], decisions=size, policy_sha256=weights_hash(session.actor),
                gradient_norm=float(norm),approximate_kl=kl/size,clip_fraction=clipped/size,
                kl_early_stopped=stopped,optimizer_steps=steps,kl_stop_threshold=.03,
                critical_decisions=len(critical),critical_decision_weight=critical_weight,
                adam_step=int(next(iter(session.optimizer.state.values()))['step'].item()))


def collector_config(initial):
    config = initial['config']
    if 'collector_config' in config:
        return config['collector_config']
    if 'routes' in config:
        # The original formal session recorded the collector's source checkpoint.
        source = Path(config['start_checkpoint'])
        if hashlib.sha256(source.read_bytes()).hexdigest() != config['start_checkpoint_sha256']:
            raise ValueError('Archived collector configuration source differs from the training protocol')
        return torch.load(source, weights_only=True, map_location='cpu')['config']
    return config


def train(options):
    run = options.run.resolve()
    source = options.checkpoint.resolve()
    training_map = getattr(options, 'training_map', None)
    initial = torch.load(source,weights_only=True,map_location='cpu')
    collector = collector_config(initial)
    routes = [FLY_UNDERPASS,TWO_JUMP_SEQUENCE,GROUND_SEQUENCE,UNDULATING]
    policy_led = getattr(options,'policy_led',False)
    route_choice = getattr(options,'route_choice',False)
    if policy_led:
        routes = [TWO_JUMP_SEQUENCE, FLY_UNDERPASS, GROUND_SEQUENCE, TWO_JUMP_SEQUENCE, UNDULATING, THRESHOLD]
    if route_choice:
        routes[:2] = [FLY_UNDERPASS,TWO_JUMP_SEQUENCE]
    protocol = dict(method='M',routes=routes,episodes=options.episodes,validation_route=UNDERPASS_SEQUENCE,
                    held_out_complete_route=FULL_FIELD, start_checkpoint=str(source),
                    start_checkpoint_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    learning_rate=initial['optimizer']['param_groups'][0]['lr'],ratio_clip=.2,
                    gradient_clip=.5,adam_steps_per_episode=1,training_seed=initial['seed'],
                    wave_yaw_offsets_deg=[0,-1,1,-2,2,0], slope_impulse_seed_start=0)
    if policy_led:
        protocol.pop('adam_steps_per_episode')
        protocol.update(policy_led=True, ppo_epochs=4, minibatch=128, action_distribution='learned_beta_residual_v2',
                        threshold_runup_accel_m_s2=[.8,1.5], threshold_straighten_distance_m=[.35,1.2],
                        final_comparison=dict(routes=[THRESHOLD_SEQUENCE,UNDERPASS_SEQUENCE,GROUND_SEQUENCE],
                            arms=['rule','initial','trained'], policy_seeds=[1703,1704], slope_impulse_seed=101))
    if 'routes' in initial['config']:
        protocol['collector_config'] = collector
        previous = initial['config']
        protocol['slope_impulse_seed_start'] = previous['slope_impulse_seed_start'] + sum(
            previous['routes'][i % len(previous['routes'])] == GROUND_SEQUENCE for i in range(len(initial['episodes'])))
    if route_choice:
        protocol.update(route_choice=True,action_distribution='route_branch_and_forward_speed_v3',
                        steering_owner='local_path_tracker', shelf_descent='normal_assisted_hop',
                        shelf_min_release_speed_m_s=.8, shelf_ballistic_rise_target_m=.025)
        protocol['final_comparison']['routes'].append(FLY_UNDERPASS)
        if getattr(options,'first_shelf_hop',False):
            protocol['assigned_first_connector']='shelf_hop'
    if getattr(options,'point_goals',False):
        routes=[GOAL_NAV]
        goal_cases=(json.loads(options.goal_cases_file.read_text()) if options.goal_cases_file else
                    training_goals(options.episodes,options.goal_seed))
        if len(goal_cases)!=options.episodes:
            raise ValueError('Goal-case count must match episode budget')
        protocol.update(routes=routes,goal_cases=goal_cases,
                        goal_seed=options.goal_seed,planner_objective='minimum candidate path length in horizontal CAD metres',
                        threshold_straighten_rate_at_10_deg_rad_s=[.6,1.2],
                        threshold_straighten_rate_proposal_rad_s=1.,critical_decision_weight=32)
        comparison_file=getattr(options,'comparison_goals_file',None)
        holdouts=(json.loads(comparison_file.read_text()) if comparison_file else
                  FOCUS_HOLDOUT_GOALS if options.goal_cases_file else HOLDOUT_GOALS)
        if not holdouts:
            raise ValueError('Point-goal comparisons require at least one held-out case')
        cases={f'holdout_goal_{i+1}':case for i,case in enumerate(holdouts)}
        protocol['final_comparison'].update(routes=list(cases),goal_cases=cases)
        protocol['validation_route']=GOAL_NAV
    if training_map is not None:
        protocol.update(training_collision_map=training_map, comparison_collision_map='v10')
    comparison_seeds=getattr(options,'comparison_seeds',None)
    if comparison_seeds is not None:
        if not policy_led:
            raise ValueError('Comparison seeds require paired policy evaluation')
        protocol['final_comparison']['policy_seeds']=comparison_seeds
    speed_scale=getattr(options,'speed_head_scale',None)
    if speed_scale is None:
        speed_scale=initial['config'].get('speed_head_scale',1.)
    if not 0. < speed_scale < float('inf'):
        raise ValueError('Finite positive speed-head scale required')
    if speed_scale != 1.:
        protocol['speed_head_scale']=float(speed_scale)
    if getattr(options,'efficiency_training',False):
        protocol.update(ppo_epochs=6, critical_decision_weight=16,
            reward_contract=asdict(RewardContract(version='full_route_fast_success_b8',
                time_cost_per_s=.90, positive_work_cost_per_J=.0025,
                accepted_skill_switch_cost=.01, success_bonus=30., failure_bonus=-45.)))
    session = PolicySession(run, protocol, resume=options.resume, seed=initial['seed'], warm_start=source)
    # Keep historical PPO rewards intact while displaying reviewed task outcomes.
    reviewed_success_delta = 0
    for episode in session.episodes:
        review = run/episode['directory']/'acceptance_review.json'
        if 'training' in episode and review.is_file():
            reviewed_success_delta += int(json.loads(review.read_text())['task_completed'])-int(episode['training']['success'])
    stopping = False
    def stop(*unused):
        nonlocal stopping
        stopping = True
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,stop)
    progress = {}
    def completed_count():
        return sum(row['stop_reason']!='software_exception' for row in session.episodes)
    def status(phase, **values):
        progress.update(values)
        completed = [row['training'] for row in session.episodes if 'training' in row]
        training_successes=sum(x['success'] for x in completed)
        write_status(run/'status.json',dict(**progress,phase=phase,pid=os.getpid(),budget=options.episodes,
                     completed_episodes=completed_count(),archived_software_errors=len(session.episodes)-completed_count(),updates=len(completed),
                     dynamics_device='cpu', lidar_device='cuda:0' if options.cuda else 'cpu', learner_device='cuda:0' if options.cuda else 'cpu',
                     successes=training_successes+reviewed_success_delta,training_successes=training_successes,
                     last_update=completed[-1] if completed else None))
    def finish(path, result):
        usable = result['policy_sampling']['decisions'] and not result.get('software_exception') and result['stop_reason']!='user_stop'
        session.commit(path,result,update=partial(update_policy,cuda=options.cuda,epochs=protocol.get('ppo_epochs',1),
            minibatch=protocol.get('minibatch'),critical_weight=protocol.get('critical_decision_weight',1)) if usable else None)
        if result.get('software_exception') or result['stop_reason']=='software_exception':
            raise RuntimeError(f'Official collector failed in {path}')
        return result['stop_reason']!='user_stop'
    try:
        write_status(run/'protocol.json',protocol)
        if session.pending:
            path=run/session.pending
            if (path/'report.json').is_file():
                finish(path,json.loads((path/'report.json').read_text()))
        while completed_count()<options.episodes and not stopping and not (run/'STOP').exists():
            i=completed_count()
            route=routes[i%len(routes)]
            cycle=i//len(routes)
            argv=dict(collector,task=route,run_id=run.name,live=True,sample_policy=True,cuda_lidar=options.cuda,policy_led=policy_led,route_choice=route_choice)
            argv['assigned_shelf_hop']=i==0 and protocol.get('assigned_first_connector')=='shelf_hop'
            if route==GOAL_NAV:
                argv.update(**protocol['goal_cases'][i],wave_v23_heading_hold=True,wave_friction=1.1)
            if route==UNDULATING:
                argv.update(wave_v23_heading_hold=True,wave_friction=1.1,
                            start_yaw_offset_deg=protocol['wave_yaw_offsets_deg'][cycle%6])
            if route==GROUND_SEQUENCE:
                argv.update(disturbance_seed=protocol['slope_impulse_seed_start']+cycle)
            path=session.begin()
            status('collecting',episode=i+1,active_path=path.name,task=route,
                   goal_cad_xy=argv.get('goal_cad_xy'))
            with collision_map(training_map):
                result=execute_route(argparse.Namespace(**argv),out=path,session=session,interrupted=lambda:stopping)
            status('updating')
            if not finish(path,result):
                break
        complete = completed_count()==options.episodes
        if complete and policy_led:
            from .compare_final_policies import compare_final
            with collision_map(protocol.get('comparison_collision_map')):
                complete = compare_final(run,protocol,collector,session,initial,cuda=options.cuda,status=status,
                                         interrupted=lambda:stopping or (run/'STOP').exists())
        status('complete' if complete else 'stopped')
    except BaseException as exc:
        status('error',error=repr(exc))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--episodes',default=24,type=int)
    parser.add_argument('--cuda',action='store_true',help='Compute static CAD LiDAR rays and PPO gradients on CUDA')
    parser.add_argument('--training-map',choices=('v10','compact_v2'),
                        help='Record the sampling map in the checkpoint; final comparisons use v10')
    parser.add_argument('--speed-head-scale',type=float,help='Scale only ground-speed logits; inherited from the checkpoint when omitted')
    parser.add_argument('--efficiency-training',action='store_true',help='Use the recorded B8 success-and-time reward and six PPO epochs')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--point-goals',action='store_true',help='Train using only spawn and destination coordinates on the official field')
    parser.add_argument('--goal-seed',type=int,default=20261118)
    parser.add_argument('--goal-cases-file',type=Path,help='CAD start and goal coordinates for a focused training batch')
    parser.add_argument('--comparison-goals-file',type=Path,help='Separate held-out CAD start and goal cases for paired batch comparisons')
    parser.add_argument('--comparison-seeds',nargs='+',type=int,help='Matched action seeds for initial and trained policy comparisons')
    parser.add_argument('--policy-led',action='store_true',help='Train learned motion and threshold runup parameters, then run paired final comparisons')
    parser.add_argument('--route-choice',action='store_true',help='Learn connector choice and forward pace with tracker-owned steering')
    parser.add_argument('--first-shelf-hop',action='store_true',help='Train the requested shelf maneuver on the first route; subsequent routes keep the learned branch choice')
    opts=parser.parse_args()
    if opts.first_shelf_hop or opts.point_goals:
        opts.route_choice=True
    if opts.route_choice:
        opts.policy_led=True
    if opts.episodes<=0:parser.error('Positive episode budget required')
    with (base.ROOT/'work/mission_20261111/mission_execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(opts)
