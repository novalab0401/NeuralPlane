"""
Launch / hit statistics of one policy flying both aircraft (2026-12-10, WORKLOG section 16): why do trained policies
draw against each other? usage: python mirror_stats.py bvr_attack_bt/25 [--fights 2000]. Deterministic, no noise.
Counts the env's own statistics (BVREnv.pop_stats) over every fight that ended within max_time.
"""
import argparse, os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from envs.bvr_env import BVREnv  # noqa
from crossplay import load_actor  # noqa

p = argparse.ArgumentParser(); p.add_argument('pilot'); p.add_argument('--fights', type=int, default=2000)
p.add_argument('--config', default='bvr_attack_bt'); p.add_argument('--seed', type=int, default=11)
a = p.parse_args()
env = BVREnv(num_envs=a.fights, config=a.config, random_seed=a.seed, device='cuda:0', overrides={'opponent': 'self', 'missiles': [4, 4]})
env.reset()
actor, path = load_actor(a.pilot, env, torch.device('cuda:0'))
h = torch.zeros((env.n, 1, 128), device='cuda:0')
first = torch.zeros(a.fights, dtype=torch.bool, device='cuda:0')
used_at_end = []
for t in range(int(env.config.max_time) + 1):
    with torch.no_grad():
        act, _, h = actor(env._obs(), h, torch.ones((env.n, 1), device='cuda:0'), deterministic=True)
    lock = env.lock.view(-1, 2).float().mean().item()
    env.step(act.long())
    if t in (30, 60, 120, 200, 290):
        pos = env._pos_si().view(-1, 2, 3); rng = (pos[:, 0] - pos[:, 1]).norm(dim=-1) / 1000
        print(f't={t:3d}s  range km median {rng.median():.1f}  in launch cone/lock {lock:.3f}  missiles used/aircraft {env.used.float().mean():.2f}  alive {env.alive.float().mean():.3f}', flush=True)
s = env.pop_stats()
print(a.pilot, {k.replace('bvr/', ''): round(v, 3) for k, v in s.items()})
print('missiles used per aircraft at the end (fights still running):', env.used.float().mean().item())
