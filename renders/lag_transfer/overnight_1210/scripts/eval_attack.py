"""
Fight statistics of one pilot on a BVR config (GPU, lag_f16): outcomes, kills, losses, launches, hit rate, with the
evading and the straight-flying scripted opponent counted apart (config scripted_tactic).

usage: python eval_attack.py bvr_attack_robust rule|tactic|<exp>/<episode> [--fights 2000] [--seed 11] [--stick 0]
Deterministic policy (argmax), no observation noise, as compare_fights.py.
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'renders', 'lag_transfer', 'scripts'))
from envs.bvr_env import BVREnv, MissileModel  # noqa: E402
from compare_fights import make_pilot  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('config')
    p.add_argument('pilot')
    p.add_argument('--fights', type=int, default=2000)
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--stick', type=float, default=0.0)
    p.add_argument('--set', nargs='*', default=[], help='config overrides key=value (YAML values), e.g. bt_defend_range_km=[15,40]')
    args = p.parse_args()
    import yaml
    overrides = {k: yaml.safe_load(v) for k, v in (a.split('=', 1) for a in args.set)}

    env = BVREnv(num_envs=args.fights, config=args.config, random_seed=args.seed, device=args.device, overrides=overrides)
    env.reset()
    base = make_pilot(args.pilot, env, args.seed, args.stick)
    if '/' not in args.pilot:                    # scripted pilots return actions for every aircraft: keep red's
        pilot = lambda obs, t: base(obs, t)[env.learner]
    else:
        pilot = base
    E = args.fights
    # the env restarts a finished fight inside step(), which clears how its aircraft were lost: catch it first
    caught = {}
    orig_reset = env._reset

    def _reset(mask):
        if mask.any():
            rows = mask.repeat_interleave(2).nonzero().squeeze(-1).cpu().numpy()
            c = env.cause.cpu().numpy()
            for r in rows:
                caught[r] = c[r]
        orig_reset(mask)
    env._reset = _reset
    tactic = env.tactic.cpu().numpy().copy()
    bt = env.bt
    if bt is not None:                           # the blue pilot each first fight drew (behaviour-tree opponent)
        traits = {k: getattr(bt, k)[1::2].cpu().numpy().copy() for k in ('beamer', 'crank60', 'double', 'runner') + (('skater',) if bt.p_skate > 0 else ())}
        n_nodes = 9 if bt.p_skate > 0 else 8     # 'skate' (WORKLOG section 15) only exists when it is switched on
        node_count = np.zeros(n_nodes)
    done = np.zeros(E, bool)
    outcome = np.zeros(E, int)
    end_t = np.zeros(E)
    cause = np.zeros(2 * E, int)
    launches = np.zeros(2 * E)
    hits = np.zeros(2 * E)
    lrange = []
    M = env.M
    for t in range(int(env.config.max_time) + 1):
        if done.all():
            break
        obs = env._obs()[env.learner].cpu()
        used_before = env.used.cpu().numpy().copy()
        st_before = env.missiles.status.cpu().numpy().copy()
        pos = env._pos_si().cpu().numpy()
        a_red = pilot(obs, t).to(env.device)
        if bt is not None:                       # which leaf decided blue's last move, while its first fight lasts
            nd = bt.node[1::2].cpu().numpy()
            ok = (~done) & (nd >= 0)
            node_count += np.bincount(nd[ok], minlength=n_nodes)
        env.step(a_red)
        used = env.used.cpu().numpy()
        st = env.missiles.status.cpu().numpy()
        live = ~np.repeat(done, 2)
        new = (used > used_before) & live
        for r in np.nonzero(new)[0]:
            launches[r] += used[r] - used_before[r]
            lrange.append(np.linalg.norm(pos[r ^ 1] - pos[r]) / 1000)
        hit = (st_before == MissileModel.LAUNCHED) & (st == MissileModel.HIT)
        for slot in np.nonzero(hit)[0]:
            if live[slot // M]:
                hits[slot // M] += 1
        oc = env.outcome.cpu().numpy()
        ended = (oc != 0) & ~done
        if ended.any():
            for k in np.nonzero(ended)[0]:
                cause[2 * k:2 * k + 2] = caught[2 * k], caught[2 * k + 1]
        outcome[ended] = oc[ended]
        end_t[ended] = t + 1
        done |= ended

    def summary(mask, name):
        n = mask.sum()
        if not n:
            return f'{name}: no fights'
        red_lost = cause[0::2][mask] > 0
        blue_lost = cause[1::2][mask] > 0
        rk = (cause[1::2][mask] == 1)          # blue shot down = red's kill
        rl = (cause[0::2][mask] == 1)
        out = (cause[0::2][mask] == 2)
        rows = np.nonzero(mask)[0]
        rl_ = launches[2 * rows].sum()
        rh_ = hits[2 * rows].sum()
        return (f'{name}: {n} fights | red kills blue {rk.mean():.3f} | red shot down {rl.mean():.3f} | red out of limits '
                f'{out.mean():.3f} | red wins (blue lost, red alive) {(blue_lost & ~red_lost).mean():.3f} | both lost '
                f'{(blue_lost & red_lost).mean():.3f} | red launches/fight {rl_ / n:.2f} | red kills/launch '
                f'{(rk.sum() / rl_ if rl_ else 0):.3f} | blue launches/fight {launches[2 * rows + 1].sum() / n:.2f} | '
                f'fight length {end_t[mask].mean():.0f} s')
    print(f'{args.config} pilot={args.pilot} fights={E} seed={args.seed} stick={args.stick} overrides={overrides}')
    print(summary(np.ones(E, bool), 'all     '))
    print(summary(~tactic, 'straight'))
    print(summary(tactic, 'evading '))
    if bt is not None:
        from envs.bvr_bt import NODES
        for k, v in traits.items():
            print(summary(v, f'blue {k:7s}'), '|', summary(~v, f'not').split(' | ')[0], ' kills ',
                  f"{(cause[1::2][~v] == 1).mean():.3f}" if (~v).any() else '-')
        tot = node_count.sum()
        print('blue behaviour-tree leaves (share of decisions): ' + ', '.join(f'{NODES[i]} {node_count[i] / tot:.3f}' for i in range(n_nodes)))
    if lrange:
        print(f'red+blue launch range km: median {np.median(lrange):.1f}, 10-90% {np.percentile(lrange, 10):.1f}-{np.percentile(lrange, 90):.1f}')


if __name__ == '__main__':
    main()
