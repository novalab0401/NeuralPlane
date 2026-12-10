"""
Speed of NeuralPlane's LAGHeadingEnv (lag_f16 port) with random actions, environment only (no network), the
counterpart of bench_lag.py. Decisions per second summed over all envs, for several batch sizes.

    python renders/lag_transfer/heading/bench_np.py device=cuda sizes=1,64,512,4000,16000 decisions=150
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
import torch  # noqa: E402
from envs.lag_heading_env import LAGHeadingEnv  # noqa: E402

opts = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
DEV = opts.get('device', 'cuda')
SIZES = [int(s) for s in opts.get('sizes', '1,64,512,4000,16000').split(',')]
D = int(opts.get('decisions', 150))
NVEC = torch.tensor([41, 41, 41, 30])
for n in SIZES:
    env = LAGHeadingEnv(num_envs=n, random_seed=0, device=DEV)
    env.reset()
    for _ in range(5):                                         # warm-up (kernels, caches)
        env.step((torch.rand(n, 4) * NVEC).long())
    if DEV.startswith('cuda'):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(D):
        env.step((torch.rand(n, 4) * NVEC).long())
    if DEV.startswith('cuda'):
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f'LAGHeadingEnv {DEV} n={n}: {n * D} decisions in {dt:.2f} s = {n * D / dt:,.0f} decisions/s '
          f'({dt / D * 1000:.1f} ms per batched decision, resets included)', flush=True)
    del env
    if DEV.startswith('cuda'):
        torch.cuda.empty_cache()
