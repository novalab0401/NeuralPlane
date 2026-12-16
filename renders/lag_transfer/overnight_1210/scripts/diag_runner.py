"""
Why does the SL line fail to kill behaviour-tree "runners" (blue turns 180 and flies home when out of missiles)?
(2026-12-11, WORKLOG section 25). Same fights as eval_attack.py (config, seed, deterministic policy, no obs noise);
for every fight records red's missiles used, the range every second and blue's tree leaf, then for the runner fights
red did NOT win prints how they ended: red shot down / red spent all missiles / time ran out with missiles left, the
range when blue started running and at the end, and the red launches after blue started running.
usage: python diag_runner.py <exp>/<ep> [--fights 1000] [--seed 11]   (NP_FIRE_THRESHOLD works as in eval_attack.py)
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'renders', 'lag_transfer', 'scripts'))
from envs.bvr_env import BVREnv  # noqa: E402
from envs.bvr_bt import NODES  # noqa: E402
from compare_fights import make_pilot  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('pilot')
p.add_argument('--config', default='bvr_attack_bt')
p.add_argument('--fights', type=int, default=1000)
p.add_argument('--seed', type=int, default=11)
args = p.parse_args()
env = BVREnv(num_envs=args.fights, config=args.config, random_seed=args.seed, device='cuda:0')
env.reset()
pilot = make_pilot(args.pilot, env, args.seed, 0.0)
E = args.fights
runner = env.bt.runner[1::2].cpu().numpy().copy()
RUN = NODES.index('winchester_run')
done = np.zeros(E, bool); outcome = np.zeros(E, int); end_t = np.zeros(E)
rng = np.full((E, int(env.config.max_time) + 2), np.nan)
run_start = np.full(E, -1); used_at_run = np.full(E, -1); red_used = np.zeros(E)
for t in range(int(env.config.max_time) + 1):
    if done.all():
        break
    obs = env._obs()[env.learner].cpu()
    pos = env._pos_si().cpu().numpy()
    d = np.linalg.norm(pos[1::2] - pos[0::2], axis=-1) / 1000
    rng[~done, t] = d[~done]
    nd = env.bt.node[1::2].cpu().numpy()
    used = env.used.cpu().numpy()[0::2]
    first = (~done) & (nd == RUN) & (run_start < 0)
    run_start[first] = t; used_at_run[first] = used[first]
    red_used[~done] = used[~done]
    env.step(pilot(obs, t).to(env.device))
    oc = env.outcome.cpu().numpy()
    ended = (oc != 0) & ~done
    outcome[ended] = oc[ended]; end_t[ended] = t + 1
    done |= ended
nmis = env.config.missiles[0]
print(f'{args.pilot} vs tree, {E} fights, seed {args.seed}; outcome 1 red wins, 2 blue wins, 3 both lost, 4 both alive')
for name, m in (('runner', runner), ('not runner', ~runner)):
    nw = m & (outcome != 1)
    print(f'{name}: {m.sum()} fights, red did not win {nw.sum()} ({nw.sum() / m.sum():.3f})')
nw = runner & (outcome != 1)
ran = nw & (run_start >= 0)
print(f'runner fights red did not win: outcome counts {dict(zip(*np.unique(outcome[nw], return_counts=True)))}; '
      f'blue actually ran in {ran.sum()}')
for k in np.nonzero(ran)[0]:
    rs = run_start[k]; et = int(end_t[k])
    after = red_used[k] - used_at_run[k]
    r_end = rng[k, et - 1]
    print(f'  fight {k:4d}: outcome {outcome[k]}, end {et:3d} s, blue ran at {rs:3d} s at {rng[k, rs]:5.1f} km, '
          f'range at end {r_end:5.1f} km, red missiles used {int(red_used[k])}/{nmis} ({int(used_at_run[k])} before blue ran)')
ok = runner & (outcome == 1) & (run_start >= 0)
if ok.any():
    print(f'for comparison, runner fights red WON after blue ran ({ok.sum()}): range when blue ran median '
          f'{np.median(rng[ok, run_start[ok]]):.1f} km; red missiles left when blue ran median {np.median(nmis - used_at_run[ok]):.0f}')
