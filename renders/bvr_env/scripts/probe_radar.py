"""
Do the radar and seeker limits change who gets hit? No training involved.

Red flies at blue and launches one missile at 35 km. Then four cases, 300 fights each, in bvr_selfplay_radar
and, for comparison, in bvr_selfplay (perfect sensors):
    red keeps pointing at blue (radar support) or turns away right after the launch (no support),
    blue keeps flying straight at red or turns 90 degrees to the side when the missile is launched.
Blue never launches. Prints the share of those missiles that hit.
    python renders/bvr_env/scripts/probe_radar.py
"""
import os
import sys
import torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', '..'))
sys.path.insert(0, ROOT)
from envs.bvr_env import BVREnv  # noqa: E402

DEV, PER = 'cuda:0', 300
CASES = [('keeps radar on blue', 'flies straight in'), ('keeps radar on blue', 'turns 90 deg aside'),
         ('turns away after launch', 'flies straight in'), ('turns away after launch', 'turns 90 deg aside')]

for config in ('bvr_selfplay_radar', 'bvr_selfplay'):
    # one missile for red, a long fight, and nobody else launching
    env = BVREnv(num_envs=PER * len(CASES), config=config, random_seed=0, device=DEV,
                 overrides=dict(missiles=[1, 0], init_range_km=[50, 60], init_heading_error_deg=5))
    cfg = env.config
    case = torch.arange(len(CASES), device=DEV).repeat_interleave(PER)
    idx = lambda deg: cfg.heading_offsets_deg.index(deg)
    hits = torch.zeros(len(CASES), device=DEV)
    done = torch.zeros(env.num_envs, dtype=torch.bool, device=DEV)
    red, blue = torch.arange(0, env.n, 2, device=DEV), torch.arange(1, env.n, 2, device=DEV)
    for _ in range(200):
        pos = env._pos_si()
        rng = (pos[blue] - pos[red]).norm(dim=-1)
        launched = env.used[red] > 0
        a = torch.zeros((env.n, 4), dtype=torch.long, device=DEV)
        a[:, 1], a[:, 2] = cfg.climb_angles_deg.index(0), len(cfg.speeds_fps) - 1
        a[red, 3] = (rng <= 35000).long()
        a[red, 0] = torch.where(launched & (case >= 2), idx(180), idx(0))
        a[blue, 0] = torch.where(launched & (case % 2 == 1), idx(90), idx(0))
        env.step(a)
        ended = (env.outcome != 0) & ~done
        # a fight ends when the missile hits (blue lost) or once it has missed; the env has already restarted it
        hit = ended & (env.outcome == 1)
        hits.index_add_(0, case[hit], torch.ones(int(hit.sum()), device=DEV))
        done |= ended
        if done.all():
            break
    print(f"\n{config}: share of red's missiles that hit ({PER} fights per case)")
    for i, (r, b) in enumerate(CASES):
        print(f"    red {r:24s} blue {b:20s} {hits[i] / PER * 100:5.1f}%   (fights finished {int((done & (case == i)).sum())})")
