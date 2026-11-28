"""End-of-training paired comparisons with identical physics, routes and execution limits."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from .run_navigation import execute_route, GROUND_SEQUENCE
from .policy_sampling import weights_hash
from .goal_planner import GOAL_NAV


def compare_final(run, protocol, collector, session, initial, *, cuda, status, interrupted):
    spec = protocol['final_comparison']
    folder = run/'final_comparison'
    folder.mkdir(exist_ok=True)
    actor = type(session.actor)(mapped_route=True).eval()
    actor.load_state_dict(initial['actor'])
    actors = {'initial':actor, 'trained':session.actor}
    results = []
    for route in spec['routes']:
        for arm in spec['arms']:
            seeds = spec['policy_seeds'] if arm in actors else [None]
            for seed in seeds:
                if interrupted():
                    return False
                name = f'{route}-{arm}' + ('' if seed is None else f'-{seed}')
                path = folder/name
                attempt = 1
                while path.exists():
                    if (path/'report.json').exists():
                        record = json.loads((path/'report.json').read_text())
                        if not record.get('software_exception') and record['stop_reason']!='user_stop':
                            break
                    attempt += 1
                    path = folder/f'{name}-attempt-{attempt}'
                else:
                    case=spec.get('goal_cases',{}).get(route)
                    task=GOAL_NAV if case is not None else route
                    status('comparing', active_path=str(path.relative_to(run)), task=task, comparison_arm=arm,
                           goal_cad_xy=case['goal_cad_xy'] if case else None)
                    options = dict(collector, task=task, run_id=name, live=True, cuda_lidar=cuda,
                                   sample_policy=arm in actors, policy_led=arm in actors,
                                   route_choice=protocol.get('route_choice',False),
                                   disturbance_seed=spec['slope_impulse_seed'] if route==GROUND_SEQUENCE else None)
                    frozen = None
                    if case is not None: options.update(**case,wave_v23_heading_hold=True,wave_friction=1.1)
                    if arm in actors:
                        torch.manual_seed(seed)
                        frozen = SimpleNamespace(actor=actors[arm], seed=seed, config=protocol)
                    record = execute_route(SimpleNamespace(**options), out=path, session=frozen, interrupted=interrupted)
                    if record.get('software_exception'):
                        raise RuntimeError(f'Comparison failed in {path}')
                    if record['stop_reason']=='user_stop':
                        return False
                if arm in actors:
                    info = record['policy_sampling']
                    assert info['parameter_updates']==0 and info['before_sha256']==info['after_sha256']==weights_hash(actors[arm])
                results.append(dict(route=route,arm=arm,seed=seed,path=str(path.relative_to(run)),success=record['task_completed'],
                                    physical_s=record['physical_time_s'],reason=record['stop_reason'],
                                    work_J=record.get('mechanical_positive_work_J'),flat_m_s=record.get('flat_ground_mean_speed_m_s'),
                                    stop_start_transitions=record.get('stop_start_transitions')))
    differences = {}
    for reference in ('initial','rule'):
        pairs = []
        for final in (r for r in results if r['arm']=='trained'):
            ref = next(r for r in results if r['route']==final['route'] and r['arm']==reference
                       and (reference=='rule' or r['seed']==final['seed']))
            pairs.append(dict(route=final['route'],seed=final['seed'],success_change=int(final['success'])-int(ref['success']),
                              seconds_saved=ref['physical_s']-final['physical_s'] if ref['success'] and final['success'] else None))
        differences[reference] = pairs
    output = dict(results=results, paired_trained_minus_reference=differences,
                  rule_reused_across_action_seeds=True, initial_policy_sha256=weights_hash(actor),
                  trained_policy_sha256=weights_hash(session.actor))
    (folder/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
    return True
