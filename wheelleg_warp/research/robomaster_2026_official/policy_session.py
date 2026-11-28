"""CPU high-level collection session. Checkpoints commit completed episodes, including truncations."""
from pathlib import Path
import json

import torch

from wheelleg_warp.autonomy.multiskill_policy import PublicSkillActorCritic
from .policy_sampling import MODES, weights_hash


class PolicySession:
    def __init__(self, directory, config, *, resume=False, seed=0, warm_start=None):
        self.directory = Path(directory)
        self.path = self.directory/'checkpoint.pt'
        self.config = config
        self.seed = seed
        self.episodes = []
        self.pending = None
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.actor = PublicSkillActorCritic(mapped_route=True).eval()
        self.optimizer = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        if resume:
            saved = torch.load(self.path, map_location='cpu', weights_only=True)
            if (saved['format'] != 'official_ppo_session_v1' or saved['config'] != config
                    or tuple(saved['modes']) != MODES or saved['seed'] != seed):
                raise ValueError('Checkpoint belongs to a different official protocol')
            self.actor.load_state_dict(saved['actor'])
            self.optimizer.load_state_dict(saved['optimizer'])
            self.episodes, self.pending = saved['episodes'], saved['pending']
            torch.set_rng_state(saved['torch_rng'])
        else:
            if warm_start is not None:
                saved = torch.load(warm_start, map_location='cpu', weights_only=True)
                if saved['format'] != 'official_ppo_session_v1' or tuple(saved['modes']) != MODES:
                    raise ValueError('Incompatible warm-start policy')
                self.actor.load_state_dict(saved['actor'])
                self.optimizer.load_state_dict(saved['optimizer'])
                torch.set_rng_state(saved['torch_rng'])
            self.directory.mkdir(parents=True, exist_ok=False)
            self.save()

    def save(self):
        tmp = self.path.with_suffix('.tmp')
        torch.save(dict(format='official_ppo_session_v1', modes=MODES, config=self.config, seed=self.seed,
                        actor=self.actor.state_dict(), optimizer=self.optimizer.state_dict(),
                        torch_rng=torch.get_rng_state(), episodes=self.episodes, pending=self.pending), tmp)
        tmp.replace(self.path)

    def rollout_batch(self, first_episode=0):
        from .official_ppo import prepare_episode_files
        batches, advantages = [], []
        for episode in self.episodes[first_episode:]:
            if episode['decisions']:
                batch, raw, _ = prepare_episode_files(self.actor,self.directory/episode['directory'])
                batches.append(batch)
                advantages.append(raw)
        if not batches:
            raise ValueError('No committed policy decisions in the selected episodes')
        # Each episode bootstraps independently; PPO normalization spans the collected batch.
        merged = {k:torch.cat([b[k] for b in batches]) for k in batches[0] if k!='advantage'}
        raw = torch.cat(advantages)
        merged['advantage'] = (raw-raw.mean())/(raw.std(unbiased=False)+1e-8)
        return merged

    def begin(self):
        # Preserve partial runs for diagnosis if the process died before producing its report.
        name = f'episode-{len(self.episodes)+1:05d}'
        path = self.directory/name
        attempt = 1
        while path.exists():
            attempt += 1
            path = self.directory/f'{name}-attempt-{attempt}'
        self.pending = path.name
        self.save()
        return path

    def commit(self, path, result, *, update=None):
        info = result['policy_sampling']
        if (path != self.directory/self.pending or weights_hash(self.actor) != info['before_sha256']
                or info['before_sha256'] != info['after_sha256']):
            raise ValueError('Episode or collection weights do not match pending checkpoint')
        torch.set_rng_state(torch.load(path/'policy_rng_after.pt',map_location='cpu',weights_only=True))
        record = dict(directory=path.name, decisions=info['decisions'], outcome=info['outcome'],
                      stop_reason=result['stop_reason'], bootstrap_value=info['bootstrap_value'])
        if update is not None:
            record['training'] = update(self, path, result)
        self.episodes.append(record)
        self.pending = None
        self.save()


def collect_episodes(args, root, execute, interrupted):
    config = {k:v for k,v in vars(args).items()
              if k not in ('policy_episodes','resume_policy_session','live')}
    session = PolicySession(root/args.run_id, config, resume=args.resume_policy_session)
    if session.pending:
        path = session.directory/session.pending
        if (path/'report.json').exists():
            session.commit(path, json.loads((path/'report.json').read_text()))
    while len(session.episodes) < args.policy_episodes and not interrupted():
        path = session.begin()
        result = execute(args, out=path, session=session, interrupted=interrupted)
        session.commit(path, result)
        if result['stop_reason'] == 'user_stop' or result.get('software_exception'):
            break
