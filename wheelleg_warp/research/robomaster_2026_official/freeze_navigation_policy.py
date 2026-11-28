"""Publish a frozen, evaluated navigation actor separately from resumable training state."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from wheelleg_warp.autonomy.multiskill_policy import PublicSkillActorCritic
from wheelleg_warp.autonomy.multiskill_reward import DEFAULT
from .policy_sampling import MODES,weights_hash


def load_navigation_policy(path):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if (saved.get('format') not in ('official_ppo_session_v1','official_navigation_policy_v1')
            or tuple(saved.get('modes',()))!=MODES):
        raise ValueError('Official navigation policy schema required')
    actor=PublicSkillActorCritic(mapped_route=True).eval()
    actor.load_state_dict(saved['actor'])
    # Actor construction consumes RNG; sampling starts from the recorded evaluation seed.
    torch.manual_seed(saved['seed'])
    return SimpleNamespace(actor=actor,seed=saved['seed'],config=saved['config'])


def freeze(run,destination):
    run=Path(run).resolve();destination=Path(destination)
    status=json.loads((run/'status.json').read_text())
    if status['phase']!='complete':
        raise ValueError('Finish the planned comparisons before publishing navigation weights')
    protocol=json.loads((run/'protocol.json').read_text())
    summary=json.loads((run/'final_comparison/summary.json').read_text())
    groups={arm:[r for r in summary['results'] if r['arm']==arm] for arm in ('initial','trained')}
    keys={arm:{(r['route'],r['seed']) for r in rows} for arm,rows in groups.items()}
    expected={(route,seed) for route in protocol['final_comparison']['routes']
              for seed in protocol['final_comparison']['policy_seeds']}
    if not expected or any(keys[a]!=expected or len(groups[a])!=len(expected) for a in groups):
        raise ValueError('Complete matched initial/trained comparisons required')
    shared_success=set.intersection(*[
        {(r['route'],r['seed']) for r in rows if r['success']} for rows in groups.values()])
    scores={}
    for arm,rows in groups.items():
        returns=[];times=[];work=[];paired_cost=[]
        for row in rows:
            report=json.loads((run/row['path']/'report.json').read_text())
            info=report['policy_sampling']
            if (bool(row['success'])!=bool(report['task_completed']) or info['parameter_updates']!=0
                    or info['before_sha256']!=info['after_sha256']
                    or info['before_sha256']!=summary[f'{arm}_policy_sha256']):
                raise ValueError('Comparison outcome or frozen-weight provenance differs')
            if row['success'] and not (report['physical_constraints_satisfied'] and report['collision_constraints_satisfied']):
                raise ValueError('A selected success must retain physical and collision constraints')
            returns.append(float(info['discounted_return']))
            times.append(float(report['physical_time_s']))
            work.append(float(report['mechanical_positive_work_J']))
            if (row['route'],row['seed']) in shared_success:
                paired_cost.append(DEFAULT.time_cost_per_s*times[-1]+DEFAULT.positive_work_cost_per_J*work[-1])
        scores[arm]=dict(successes=sum(bool(r['success']) for r in rows),runs=len(rows),
                         mean_discounted_return=sum(returns)/len(returns),mean_physical_s=sum(times)/len(times),
                         mean_positive_work_J=sum(work)/len(work),
                         mean_physical_cost=(DEFAULT.time_cost_per_s*sum(times)+DEFAULT.positive_work_cost_per_J*sum(work))/len(rows),
                         paired_success_runs=len(paired_cost),
                         paired_success_mean_physical_cost=sum(paired_cost)/len(paired_cost) if paired_cost else None)
    # Early failures must not look efficient because they consumed less time and work.
    chosen=max(groups,key=lambda a:(scores[a]['successes'],
        -(scores[a]['paired_success_mean_physical_cost'] or 0.),a=='trained'))
    source=Path(protocol['start_checkpoint']) if chosen=='initial' else run/'checkpoint.pt'
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if chosen=='initial' and digest!=protocol['start_checkpoint_sha256']:
        raise ValueError('Batch-start checkpoint no longer matches the evaluation protocol')
    saved=torch.load(source,map_location='cpu',weights_only=True)
    actor=PublicSkillActorCritic(mapped_route=True).eval();actor.load_state_dict(saved['actor'])
    if weights_hash(actor)!=summary[f'{chosen}_policy_sha256']:
        raise ValueError('Source actor differs from the evaluated actor')
    metadata=dict(selected_arm=chosen,selection='Task success count first, then lower time/work cost on matched jointly successful cases; failure costs and label-switch penalties stay diagnostic',
                  physical_cost_weights=dict(time_per_s=DEFAULT.time_cost_per_s,positive_work_per_J=DEFAULT.positive_work_cost_per_J),
                  scores=scores,evaluation_run=str(run),source_checkpoint=str(source),source_sha256=digest,
                  actor_sha256=weights_hash(actor),training_checkpoint=str(run/'checkpoint.pt'),
                  speed_head_scale=float(protocol.get('speed_head_scale',1.)),
                  seed=int(protocol['final_comparison']['policy_seeds'][0]),
                  limitation='Selection on this development comparison only; not a generalization guarantee.')
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_suffix('.tmp')
    torch.save(dict(format='official_navigation_policy_v1',modes=MODES,actor=saved['actor'],
                    config=dict(speed_head_scale=metadata['speed_head_scale']),seed=metadata['seed'],
                    provenance=metadata),temporary)
    temporary.replace(destination)
    loaded=load_navigation_policy(destination)
    if weights_hash(loaded.actor)!=metadata['actor_sha256']:
        raise RuntimeError('Exported actor changed during serialization')
    destination.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return metadata


def publish_default(run):
    run=Path(run).resolve();destination=run/'frozen_navigation_policy.pt'
    metadata=freeze(run,destination)
    alias=run.parent/'goal_policy.pt'
    previous=str(alias.resolve()) if alias.exists() else None
    if alias.exists() and not alias.is_symlink():
        raise ValueError('Default policy is a real file; preserve it before replacing the default')
    temporary=alias.with_name('goal_policy.next.pt')
    temporary.symlink_to(destination)
    temporary.replace(alias)
    (run/'default_policy_release.json').write_text(json.dumps(dict(**metadata,
        alias=str(alias),previous_target=previous,frozen_policy=str(destination)),indent=2)+'\n')
    return metadata


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    print(json.dumps(publish_default(parser.parse_args().run),indent=2))
