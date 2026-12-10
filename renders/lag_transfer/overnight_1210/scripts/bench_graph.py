"""Decision time and GPU memory of BVREnv on lag_f16, eager vs CUDA Graph step, at training batch sizes.
usage: bench_graph.py n [n ...]   (each n in its own process run is cleaner; here one after the other)"""
import os, sys, time, gc
import torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
sys.path.insert(0, ROOT)
from envs.bvr_env import BVREnv  # noqa: E402

for n in [int(a) for a in sys.argv[1:]] or [4000]:
    for graph in (False, True):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        env = BVREnv(num_envs=n, config='bvr_attack_robust', random_seed=0, device='cuda:0',
                     overrides={'aircraft_model': 'lag_f16', 'cuda_graph': graph})
        env.reset()
        nvec = env.action_space.nvec
        act = lambda: torch.stack([torch.randint(0, int(k), (len(env.learner),), device='cuda:0') for k in nvec], -1)
        env.step(act()); env.step(act())
        torch.cuda.synchronize(); t0 = time.perf_counter()
        D = 4
        for _ in range(D):
            env.step(act())
        torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / D
        print(f'n={n} fights ({2*n} aircraft) {"graph" if graph else "eager"}: {dt*1000:.0f} ms per decision, '
              f'{n/dt:.0f} fight-decisions/s, peak GPU memory {torch.cuda.max_memory_allocated()/1e9:.2f} GB', flush=True)
        del env; gc.collect()
