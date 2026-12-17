"""Fixed-cohort evaluation for BVRTeam. See EVALUATION.md for the protocol."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'envs'))
from bvr_team_env import BVRTeamEnv
from bvr_team_bt import TeamBehaviorTree
from algorithms.ppo.ppo_actor import PPOActor

LABELS = ('blue_win', 'red_win', 'both_lost', 'draw')


def proportion(count, n):
    """Two-sided 95% Wilson score interval, including at 0 and n."""
    z = 1.959963984540054
    p = count / n
    center = (count + z*z/2) / (n + z*z)
    radius = z * math.sqrt(count*(1-p) + z*z/4) / (n + z*z)
    return dict(count=count, rate=p, ci95=[center-radius if count else 0.,
                                         center+radius if count < n else 1.])


def summarize(rows):
    n = len(rows)
    if not n or {r['fight'] for r in rows} != set(range(n)):
        raise ValueError('Expected one result for each fight ID')
    counts = dict.fromkeys(LABELS, 0)
    for r in rows:
        counts[r['outcome']] += 1
    counts['draw_including_both_lost'] = counts['draw'] + counts['both_lost']
    return {name: proportion(count, n) for name, count in counts.items()}


def load_actor(env, checkpoint, run_info):
    args = SimpleNamespace(**json.loads(run_info.read_text())['args'])
    actor = PPOActor(args, env.observation_space, env.action_space, env.device)
    actor.load_state_dict(torch.load(checkpoint, map_location=env.device, weights_only=True))
    actor.eval()
    n = len(env.learner)
    state = torch.zeros(n, args.recurrent_hidden_layers, args.recurrent_hidden_size, device=env.device)
    masks = torch.ones(n, 1, device=env.device)

    def act(obs):
        nonlocal state
        action, _, state = actor(obs, state, masks, deterministic=True)
        return action

    return act


@torch.no_grad()
def first_episodes(env, act):
    """A slot contributes exactly once. Later auto-reset episodes never enter the sample."""
    obs = env.reset()
    n = env.num_envs
    dt = env.ctrl_steps * env.config.decision_repeat * env.dt
    code = torch.zeros(n, dtype=torch.long, device=env.device)
    length = torch.zeros_like(code)
    for tick in range(1, math.ceil(env.config.max_time / dt) + 2):
        obs, _, done, *_ = env.step(act(obs))
        ended = done.reshape(n, env.num_agents)
        if not torch.equal(ended, (env.outcome != 0)[:, None].expand_as(ended)):
            raise RuntimeError('Learner done flags disagree with fight outcomes')
        first = (code == 0) & ended[:, 0]
        code[first] = env.outcome[first]
        length[first] = tick
        if (code != 0).all():
            break
    if not ((code >= 1) & (code <= len(LABELS))).all():
        raise RuntimeError('Incomplete cohort or invalid outcome. No partial rates reported.')
    return [dict(fight=i, outcome=LABELS[c-1], decisions=t, seconds=t*dt)
            for i, (c, t) in enumerate(zip(code.tolist(), length.tolist()))]


def condition(exp, loss):
    if exp == 3:
        if loss is None or not 0 < loss < 1:
            raise ValueError('Exp 3 requires 0 < --loss < 1')
    elif loss is not None:
        raise ValueError('--loss is only for Exp 3')
    return dict(opponent='scripted', scripted_pilot='bt', enemy_info='full' if exp == 0 else 'tracks',
                link_loss=1. if exp == 1 else (loss or 0.), ally_state=True, ally_info=True,
                red_enemy_info='tracks', red_ally_info=True, red_link_loss=0., obs_noise_std=0.)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    blue = parser.add_mutually_exclusive_group(required=True)
    blue.add_argument('--actor', type=Path, help='episode_N/actor_latest.pt')
    blue.add_argument('--baseline', choices=['tree', 'rule', 'random'])
    parser.add_argument('--run-info', type=Path)
    parser.add_argument('--seed', type=int, default=21001)
    parser.add_argument('--fights', type=int, default=2000)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--exp', type=int, choices=range(4), default=2)
    parser.add_argument('--loss', type=float)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.fights < 1 or not 0 <= args.seed < 2**32 or (args.run_info and not args.actor):
        parser.error('Use positive fights, uint32 seed, and --run-info only with --actor')
    if args.out.exists():
        parser.error('Choose a new --out directory to preserve existing runs')
    try:
        overrides = condition(args.exp, args.loss)
    except ValueError as exc:
        parser.error(str(exc))
    torch.set_num_threads(1)
    env = BVRTeamEnv(args.fights, 'bvr_team', random_seed=args.seed, device=args.device, overrides=overrides)
    meta = dict(fights=args.fights, seed=args.seed, exp=args.exp, device=args.device, torch=str(torch.__version__),
                evaluation=env.run_info(), overrides=overrides, blue=args.baseline or 'actor',
                config_sha256=sha(ROOT / 'envs/configs/bvr_team.yaml'), interval='Wilson 95%')
    if args.actor:
        info = args.run_info or args.actor.resolve().parents[1] / 'run_info.json'
        meta.update(checkpoint=str(args.actor.resolve()), actor_sha256=sha(args.actor),
                    training=json.loads(info.read_text()))
        act = load_actor(env, args.actor, info)
    else:
        meta['blue_seed'] = args.seed + 1
        if args.baseline == 'tree':
            mirror = TeamBehaviorTree(env, seed=args.seed + 1, team=0)
            mirror.reset(torch.ones(args.fights, dtype=torch.bool, device=env.device))
            act = lambda obs: mirror.act(env._obs())[env.learner]
        elif args.baseline == 'random':
            gen = torch.Generator().manual_seed(args.seed + 1)
            def act(obs):
                return torch.stack([torch.randint(int(k), (len(obs),), generator=gen)
                                    for k in env.action_space.nvec], -1).to(env.device)
        else:
            del meta['blue_seed']
            def act(obs):
                # Call the existing smoke rule for Blue only. Restore the Red tree before step().
                tree, env.bt = env.bt, None
                try:
                    return env.scripted_action()[env.learner]
                finally:
                    env.bt = tree
    rows = first_episodes(env, act)
    meta['outcomes'] = summarize(rows)
    meta['mean_seconds'] = sum(r['seconds'] for r in rows) / len(rows)
    args.out.mkdir(parents=True)
    with (args.out / 'fights.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.out / 'summary.json').write_text(json.dumps(meta, indent=2, allow_nan=False) + '\n')
    for name, item in meta['outcomes'].items():
        low, high = item['ci95']
        print(f"{name:26s} {item['count']}/{len(rows)}  {item['rate']:.3%}  [{low:.3%}, {high:.3%}]")


if __name__ == '__main__':
    main()
