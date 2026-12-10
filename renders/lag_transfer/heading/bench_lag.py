"""
Speed of LAG's own HeadingTask env (JSBSim, one process, one aircraft at a time): decisions per second with random
actions, environment only (no network). Run from LAG's folder:  cd <LAG> && python <this file> [decisions=3000]
"""
import os
import sys
import time
import types
sys.path.insert(0, os.getcwd())
sys.modules.setdefault('wandb', types.SimpleNamespace(agent=None))
import numpy as np  # noqa: E402
from envs.JSBSim.envs.singlecontrol_env import SingleControlEnv  # noqa: E402

D = int(dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a).get('decisions', 3000))
env = SingleControlEnv('1/heading')
env.seed(0)
env.reset()
rng = np.random.default_rng(0)
t0 = time.perf_counter()
for _ in range(D):
    a = rng.integers(0, env.action_space.nvec)[None]
    _, _, done, _ = env.step(a)
    if np.asarray(done).any():
        env.reset()
dt = time.perf_counter() - t0
print(f'LAG SingleControlEnv heading: {D} decisions in {dt:.1f} s = {D / dt:.0f} decisions/s (one CPU process, resets included)')
