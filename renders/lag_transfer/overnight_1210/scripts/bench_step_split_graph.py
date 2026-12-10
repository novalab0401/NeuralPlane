"""(CUDA Graph step) Where the time goes in one 1/60 s step of BVREnv on lag_f16: sim.step() (physics + f16.xml FCS) vs the rest of
model.update (bridge, read-out) vs the env's own work (flight controller, missiles, checks)."""
import os, sys, time
import torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
sys.path.insert(0, ROOT)
from envs.bvr_env import BVREnv  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
env = BVREnv(num_envs=n, config='bvr_attack_robust', random_seed=0, device='cuda:0', overrides={'aircraft_model': 'lag_f16', 'cuda_graph': True})
env.reset()
m = env.model
T = {'sim.step': 0.0, 'model.update': 0.0, 'env._sim_step': 0.0}
orig_step, orig_update, orig_sim = m.sim.step, m.update, env._sim_step
def timed(name, f):
    def g(*a, **k):
        torch.cuda.synchronize(); t0 = time.perf_counter(); r = f(*a, **k); torch.cuda.synchronize()
        T[name] += time.perf_counter() - t0; return r
    return g
m._sim_step = timed('sim.step', m._sim_step)
m.update = timed('model.update', orig_update)
env._sim_step = timed('env._sim_step', orig_sim)
nvec = env.action_space.nvec
act = lambda: torch.stack([torch.randint(0, int(k), (len(env.learner),), device='cuda:0') for k in nvec], -1)
env.step(act())
for k in T: T[k] = 0.0
torch.cuda.synchronize(); t0 = time.perf_counter()
D = 3
for _ in range(D):
    env.step(act())
torch.cuda.synchronize(); tot = (time.perf_counter() - t0) / D
steps = D * env.config.decision_repeat * env.ctrl_steps
print(f'n={n}: decision {tot*1000:.0f} ms = {steps//D} sim steps; per sim step: env._sim_step {T["env._sim_step"]/steps*1000:.2f} ms, '
      f'model.update {T["model.update"]/steps*1000:.2f} ms, of which sim.step {T["sim.step"]/steps*1000:.2f} ms; '
      f'outside _sim_step per decision {(tot - T["env._sim_step"]/D)*1000:.0f} ms (flight controller, commands, obs)')
