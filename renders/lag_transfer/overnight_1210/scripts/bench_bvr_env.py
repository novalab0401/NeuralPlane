"""
Throughput of BVREnv (lag_f16, GPU) against the number of parallel fights, with random actions (env only, resets
included). Decides how many fights to train with at once.

usage: python bench_bvr_env.py bvr_selfplay_robust 1000 4000 8000 16000 [--decisions 20]
"""
import argparse
import os
import sys
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
sys.path.insert(0, ROOT)
from envs.bvr_env import BVREnv  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('config')
    p.add_argument('sizes', type=int, nargs='+')
    p.add_argument('--decisions', type=int, default=20)
    args = p.parse_args()
    for n in args.sizes:
        env = BVREnv(num_envs=n, config=args.config, random_seed=0, device='cuda:0')
        env.reset()
        nvec = env.action_space.nvec
        g = torch.Generator(device='cuda:0').manual_seed(0)
        act = lambda: torch.stack([torch.randint(0, int(k), (len(env.learner),), device='cuda:0', generator=g) for k in nvec], -1)
        for _ in range(3):
            env.step(act())
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(args.decisions):
            env.step(act())
        torch.cuda.synchronize()
        dt = (time.time() - t0) / args.decisions
        agents = len(env.learner)
        mem = torch.cuda.max_memory_allocated() / 1e9
        print(f'{args.config}: fights {n:6d}  agents {agents:6d}  {dt * 1000:7.1f} ms per decision  '
              f'{agents / dt:9.0f} agent-decisions/s  peak GPU {mem:.2f} GB', flush=True)
        del env
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


if __name__ == '__main__':
    main()
