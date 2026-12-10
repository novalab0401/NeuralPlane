"""
Where does a fight first part between lag_f16 and LAG (JSBSim)? Flies the same fights on both with a trained policy
(as compare_fights.py) for a few seconds and records, at every 1/60 s model step, the FCS's surface command and the
float64 state of one aircraft. Prints the first steps where the command and the state differ, and how they grow.
    python renders/lag_transfer/robust/scripts/step_trace.py <config> <exp>/<ep> [fight=1] [side=red] [seconds=3]
Saves robust/results/step_trace_<config>_<exp>-<ep>_fight<k>_<side>.pt
"""
import os, sys, torch, yaml
HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'scripts'))
import compare_fights as cf  # noqa: E402
from envs.bvr_env import BVREnv  # noqa: E402

CONFIG, SPEC = sys.argv[1:3]
opts = {k: yaml.safe_load(v) for k, v in (a.split('=', 1) for a in sys.argv[3:] if '=' in a)}
K, SIDE, SECONDS = int(opts.pop('fight', 1)), opts.pop('side', 'red'), int(opts.pop('seconds', 3))
ROW = 2 * K + (SIDE == 'blue')
NAMES = ('north', 'east', 'alt', 'phi', 'theta', 'psi', 'vt', 'alpha', 'beta', 'p', 'q', 'r')


def run(kind):
    env = BVREnv(num_envs=40, config=CONFIG, random_seed=3, device='cpu', overrides=dict(aircraft_model=kind, controller='fcs', **opts))
    env.reset()
    pilot = cf.make_pilot(SPEC, env, 3)
    rec = dict(cmd=[], s=[], u=[], dec=[])
    upd = env.model.update

    def hook(action):
        rec['cmd'].append(action[ROW].double().clone())
        upd(action)
        rec['s'].append(env.model.s64[ROW].double().clone())
        rec['u'].append(env.model.u[ROW].double().clone())
    env.model.update = hook
    for t in range(SECONDS):
        a = pilot(env._obs()[env.learner].cpu(), t)
        rec['dec'].append(a.clone())
        env.step(a)
    return {k: torch.stack(v) for k, v in rec.items()}


a, b = run('lag_f16'), run('jsbsim')
out = os.path.join(HERE, '..', 'results', f"step_trace_{CONFIG}_{SPEC.replace('/', '-')}_fight{K}_{SIDE}.pt")
torch.save(dict(lag_f16=a, jsbsim=b), out)
n = min(len(a['cmd']), len(b['cmd']))
dc = (a['cmd'][:n] - b['cmd'][:n]).abs()
ds = (a['s'][:n] - b['s'][:n]).abs()
du = (a['u'][:n] - b['u'][:n]).abs()
print(f'{CONFIG} {SPEC} fight {K} {SIDE}: {n} model steps; decisions equal: {[bool((x == y).all()) for x, y in zip(a["dec"], b["dec"])]}')
print('step | max |d command| (thrust, elev, ail, rud, normalised) | |d state| largest entry | |d u| (thrust lb, elev, ail, rud deg, lef)')
for i in list(range(0, 12)) + list(range(12, n, 6)):
    j = int(ds[i].argmax())
    print(f'{i:4d} | ' + ' '.join(f'{x:.1e}' for x in dc[i].tolist()) + f' | {NAMES[j]} {ds[i, j]:.2e} (alt {ds[i, 2]:.1e} ft, phi {ds[i, 3]:.1e}, vt {ds[i, 6]:.1e}, p {ds[i, 9]:.1e})'
          + ' | ' + ' '.join(f'{x:.1e}' for x in du[i].tolist()))
# per second: the largest state differences (ft, rad, ft/s, rad/s), and steps where they grow > 30x in one step
w = torch.tensor([1, 1, 1, 1e3, 1e3, 1e3, 1, 1e3, 1e3, 1e3, 1e3, 1e3], dtype=torch.float64)   # angles in mrad
m = (ds * w).max(-1).values
print('per second: largest |d state| (ft, mrad, ft/s, mrad/s) and which')
for sec in range(0, n // 60):
    seg = (ds[sec * 60:(sec + 1) * 60] * w)
    j = int(seg.max(0).values.argmax())
    print(f'  {sec:3d}-{sec + 1:3d} s: {float(seg.max()):.2e} {NAMES[j]} | |d cmd| max ' + ' '.join(f'{x:.1e}' for x in dc[sec * 60:(sec + 1) * 60].max(0).values.tolist()))
jumps = [(i, float(m[i] / max(float(m[i - 1]), 1e-300))) for i in range(1, n) if m[i] > 30 * m[i - 1] and m[i] > 1e-9]
print('steps where the largest weighted difference grew > 30x in one step:', [(i, round(i / 60, 2), f'{r:.0f}x') for i, r in jumps[:20]])
print('saved', out)
