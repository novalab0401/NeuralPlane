"""
Cross-play table (2026-12-10, WORKLOG section 16): every pilot of a pool against every other, both seats, in ONE batched
BVREnv on the GPU (one decision costs about the same for 1k or 32k fights, WORKLOG section 1).

Fight f belongs to ordered pair (A red, B blue). Red rows of the fight are flown by A, blue rows by B. Only each fight's
first ending counts (the env restarts finished fights inside step()). Outcome codes (BVREnv): 1 red wins (blue lost,
red alive), 2 blue wins, 3 both lost, 4 both alive (time ran out / missiles spent).

The point: is there rock-paper-scissors (A beats B, B beats C, C beats A) between the pilots we have trained, which
would mean single-opponent or naive self-play training can cycle, and a league (mixed opponents) is needed.

usage: python crossplay.py --pilots rule bt bvr_attack_bt/25 ... [--per-pair 200] [--config bvr_attack_bt]
       [--set opponent=self missiles=[4,4]] [--out results/crossplay_x]
Pilots: rule, bt (behaviour tree; the config must have scripted_pilot: bt), <exp>/<episode>. Deterministic policies,
no observation noise (as eval_attack.py / compare_fights.py).
"""
import argparse
import glob
import itertools
import os
import sys
import time

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, ROOT)
from envs.bvr_env import BVREnv, _ControlPolicyArgs  # noqa: E402
from algorithms.ppo.ppo_actor import PPOActor  # noqa: E402


def load_actor(spec, env, device):
    exp, ep = spec.split('/')
    runs = sorted(glob.glob(f'{ROOT}/scripts/runs/*_BVR_*_ppo_{exp}'))
    path = f'{runs[-1]}/episode_{ep}/actor_latest.pt'
    actor = PPOActor(_ControlPolicyArgs(), env.observation_space, env.action_space, device=device)
    actor.load_state_dict(torch.load(path, map_location=device))
    actor.eval()
    return actor, path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pilots', nargs='+', required=True)
    p.add_argument('--per-pair', type=int, default=200, help='fights per ordered pair (each unordered pair gets 2x)')
    p.add_argument('--config', default='bvr_attack_bt')
    p.add_argument('--set', nargs='*', default=['opponent=self', 'missiles=[4,4]'])
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--out', required=True)
    p.add_argument('--fire-threshold', nargs='*', default=[], help='exp/ep=t: that policy launches iff P(launch) >= t (act.py), 2026-12-11')
    args = p.parse_args()
    overrides = {k: yaml.safe_load(v) for k, v in (a.split('=', 1) for a in args.set)}
    P = args.pilots
    pairs = list(itertools.product(range(len(P)), repeat=2))          # (red, blue), mirror pairs included
    E = len(pairs) * args.per_pair
    red_of = np.repeat([a for a, _ in pairs], args.per_pair)
    blue_of = np.repeat([b for _, b in pairs], args.per_pair)

    dev = torch.device(args.device)
    env = BVREnv(num_envs=E, config=args.config, random_seed=args.seed, device=args.device, overrides=overrides)
    assert env.opponent == 'self', 'cross-play needs opponent: self (both aircraft from the pool)'
    env.reset()
    # rows of every pilot: red row of fight f is 2f, blue row 2f+1
    rows = {}
    for i in range(len(P)):
        r = np.concatenate([2 * np.nonzero(red_of == i)[0], 2 * np.nonzero(blue_of == i)[0] + 1])
        rows[i] = torch.as_tensor(np.sort(r), device=dev)
    actors, rnn = {}, {}
    for i, s in enumerate(P):
        if '/' in s:
            actors[i], path = load_actor(s, env, dev)
            rnn[i] = torch.zeros((len(rows[i]), 1, 128), device=dev)
            thr = dict(a.split('=') for a in args.fire_threshold).get(s)
            if thr is not None:
                actors[i].act.fire_threshold = float(thr)
            print(f'{s}: {path}' + (f'  fire threshold {thr}' if thr is not None else ''))
        elif s == 'bt':
            assert env.bt is not None, 'pilot bt needs scripted_pilot: bt in the config'
        else:
            assert s == 'rule', s
    print(f'{args.config} overrides={overrides} pilots={len(P)} pairs={len(pairs)} fights={E} seed={args.seed}', flush=True)

    done = np.zeros(E, bool)
    outcome = np.zeros(E, int)
    end_t = np.zeros(E)
    t0 = time.time()
    for t in range(int(env.config.max_time) + 1):
        if done.all():
            break
        obs = env._obs()
        action = torch.zeros((env.n, 4), dtype=torch.long, device=dev)
        need_scripted = any(s in ('rule', 'bt') for s in P)
        if need_scripted:
            # env.scripted_action() = the tree when scripted_pilot: bt, else the rule; 'rule' with bt on uses the parent
            scripted = env.scripted_action()
            if env.bt is not None and 'rule' in P:
                bt, env.bt = env.bt, None
                rule = env.scripted_action()
                env.bt = bt
            else:
                rule = scripted
        for i, s in enumerate(P):
            r = rows[i]
            if s == 'bt':
                action[r] = scripted[r]
            elif s == 'rule':
                action[r] = rule[r]
            else:
                with torch.no_grad():
                    a, _, rnn[i] = actors[i](obs[r], rnn[i], torch.ones((len(r), 1), device=dev), deterministic=True)
                action[r] = a.long()
        env.step(action)
        oc = env.outcome.cpu().numpy()
        ended = (oc != 0) & ~done
        outcome[ended] = oc[ended]
        end_t[ended] = t + 1
        done |= ended
        if t % 50 == 0:
            print(f'  t={t:3d} s  done {done.mean():.3f}  {time.time() - t0:.0f} s', flush=True)
    outcome[~done] = 4

    # per unordered pair, from A's point of view, both seats pooled
    n = len(P)
    win = np.zeros((n, n))
    loss = np.zeros((n, n))
    both = np.zeros((n, n))
    draw = np.zeros((n, n))
    cnt = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            as_red = (red_of == a) & (blue_of == b)
            as_blue = (red_of == b) & (blue_of == a) & (a != b)     # a mirror pair's fights count once
            w = (outcome[as_red] == 1).sum() + (outcome[as_blue] == 2).sum()
            l_ = (outcome[as_red] == 2).sum() + (outcome[as_blue] == 1).sum()
            k = as_red.sum() + as_blue.sum()
            win[a, b], loss[a, b], cnt[a, b] = w, l_, k
            both[a, b] = (outcome[as_red | as_blue] == 3).sum()
            draw[a, b] = (outcome[as_red | as_blue] == 4).sum()
    net = (win - loss) / cnt                     # A's net score vs B: P(A wins) - P(B wins), in [-1, 1]
    se = np.sqrt(((win + loss) / cnt - net ** 2) / cnt)   # standard error of net

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out + '.npz', pilots=np.array(P), red_of=red_of, blue_of=blue_of, outcome=outcome, end_t=end_t,
             win=win, loss=loss, both=both, draw=draw, cnt=cnt, net=net, se=se)
    short = [s.replace('bvr_', '').replace('_robust', 'R') for s in P]
    lines = [f'{args.config} overrides={overrides} fights={E} ({args.per_pair} per ordered pair) seed={args.seed} '
             f'time {time.time() - t0:.0f} s',
             'outcome over all fights: ' + ', '.join(f'{k} {(outcome == c).mean():.3f}' for c, k in
                                                     ((1, 'red wins'), (2, 'blue wins'), (3, 'both lost'), (4, 'draw'))),
             f'seat check (mirror fights only, red wins - blue wins): '
             f'{((outcome[red_of == blue_of] == 1).mean() - (outcome[red_of == blue_of] == 2).mean()):+.3f}',
             '', 'NET SCORE row vs column = P(row wins) - P(column wins), both seats pooled '
             f'({2 * args.per_pair} fights per cell; standard error about {np.nanmedian(se[~np.eye(n, dtype=bool)]):.3f})']
    w = max(len(s) for s in short) + 1
    lines.append(' ' * w + ''.join(f'{i:>7d}' for i in range(n)))
    for a in range(n):
        lines.append(f'{short[a]:<{w}}' + ''.join(f'{net[a, b]:+7.2f}' if a != b else '      .' for b in range(n))
                     + f'   [{a}] mean {np.mean([net[a, b] for b in range(n) if b != a]):+.3f}')
    lines += ['', 'DRAW share (both alive at the end)']
    for a in range(n):
        lines.append(f'{short[a]:<{w}}' + ''.join(f'{draw[a, b] / cnt[a, b]:7.2f}' for b in range(n)))
    # rock-paper-scissors: A > B > C > A with every margin beyond 2 standard errors
    cyc = []
    for a, b, c in itertools.permutations(range(n), 3):
        if a < b and a < c and all(net[x, y] > 2 * se[x, y] and net[x, y] > 0.05 for x, y in ((a, b), (b, c), (c, a))):
            cyc.append((min(net[a, b], net[b, c], net[c, a]), a, b, c))
    lines += ['', f'non-transitive triples (A>B>C>A, every margin > 2 SE and > 0.05): {len(cyc)}']
    for m, a, b, c in sorted(cyc, reverse=True)[:30]:
        lines.append(f'  {P[a]} > {P[b]} ({net[a, b]:+.2f}) > {P[c]} ({net[b, c]:+.2f}) > {P[a]} ({net[c, a]:+.2f})')
    txt = '\n'.join(lines)
    print(txt)
    open(args.out + '.txt', 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
