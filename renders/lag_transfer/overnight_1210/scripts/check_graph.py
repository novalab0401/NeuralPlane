"""Is the CUDA Graph step (envs/models/lag_f16_graph.py) bit-for-bit the eager step?

Two BVREnvs on lag_f16 with the same seed, one eager and one with cuda_graph: true, are given the same actions every
decision (random from their own generator, observation noise from the same global RNG state, so fights end and restart: the partial resets are tested too). After each
decision every per-aircraft state tensor of the sim (attributes, bus, FCS components), the model's read-out and the
observations are compared exactly. Then both are timed.

usage: check_graph.py [num_envs] [decisions] [config]
"""
import os, sys, time
import torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
sys.path.insert(0, ROOT)
from envs.bvr_env import BVREnv  # noqa: E402
from envs.models.lag_f16_graph import _paths, _get  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
D = int(sys.argv[2]) if len(sys.argv) > 2 else 60
config = sys.argv[3] if len(sys.argv) > 3 else 'bvr_attack_robust'
mk = lambda graph: BVREnv(num_envs=n, config=config, random_seed=7, device='cuda:0',
                          overrides={'aircraft_model': 'lag_f16', 'cuda_graph': graph})
A, B = mk(False), mk(os.environ.get("B_EAGER") is None)
oa, ob = A.reset(), B.reset()
resets = [0]
_orig = B.model.set_state
def _counted(rows, *a, **k):
    resets[0] += 1
    return _orig(rows, *a, **k)
B.model.set_state = _counted
gen = torch.Generator(device='cuda:0').manual_seed(3)
nvec = A.action_space.nvec


def same(x, y):
    if x is None or y is None:
        return x is y
    return x.shape == y.shape and bool(((x == y) | (x.isnan() & y.isnan())).all())


def obs_tensors(o):
    return [v for v in (o if isinstance(o, (tuple, list)) else [o]) if torch.is_tensor(v)]


worst = 0
for d in range(D):
    act = torch.stack([torch.randint(0, int(k), (len(A.learner),), device='cuda:0', generator=gen) for k in nvec], -1)
    # observation noise comes from torch's global generator: both envs draw the same numbers
    rng = torch.cuda.get_rng_state()
    ra = A.step(act)
    torch.cuda.set_rng_state(rng)
    rb = B.step(act)
    bad = []
    pa, pb = _paths(A.model.sim), _paths(B.model.sim)
    if set(pa) != set(pb):
        bad.append(f'state sets differ: {set(pa) ^ set(pb)}')
    for p in pa:
        if p in pb and not same(_get(A.model.sim, p), _get(B.model.sim, p)):
            bad.append(str(p))
    for name in ('s', 'u', 'vel', 'accel', 'failed', 'active'):
        if not same(getattr(A.model, name), getattr(B.model, name)):
            bad.append('model.' + name)
    for i, (x, y) in enumerate(zip(obs_tensors(ra[0]), obs_tensors(rb[0]))):
        if not same(x, y):
            bad.append(f'obs[{i}]')
    ends = int(A.model.sim.alive.numel() - A.model.sim.alive.sum())
    if bad:
        print(f'decision {d}: {len(bad)} differ, e.g. {bad[:6]}', flush=True)
        worst = max(worst, len(bad))
        break
    if d % 10 == 0 or d == D - 1:
        print(f'decision {d}: all {len(pa)} sim states, model read-out and obs bit-identical; '
              f'graph captures {getattr(B.model._sim_step, "captures", "eager")}; aircraft not alive now {ends}; partial resets so far {resets[0]}', flush=True)
print('RESULT', 'IDENTICAL' if worst == 0 else 'DIFFERENT', f'(n={n}, {D} decisions, config {config})')

# timing
for name, env in (('eager', A), ('graph', B)):
    env.step(act)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(3):
        env.step(act)
    torch.cuda.synchronize()
    print(f'{name}: {(time.perf_counter() - t0) / 3 * 1000:.0f} ms per decision at {n} fights', flush=True)
