"""
Per BVR decision, the autopilot targets (heading, climb, speed) and the float32/float64 positions of one aircraft,
flown on lag_f16 and on LAG (JSBSim) with a trained policy: where do the targets first differ?
    python renders/lag_transfer/robust/scripts/target_trace.py <config> <exp>/<ep> fights=0,13 seconds=58
"""
import os, sys, torch, yaml
HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'scripts'))
import compare_fights as cf  # noqa: E402
from envs.bvr_env import BVREnv  # noqa: E402

CONFIG, SPEC = sys.argv[1:3]
opts = {k: v for k, v in (a.split('=', 1) for a in sys.argv[3:] if '=' in a)}
FIGHTS = [int(x) for x in opts.pop('fights', '0').split(',')]
SECONDS = int(opts.pop('seconds', 58))


def run(kind):
    env = BVREnv(num_envs=40, config=CONFIG, random_seed=3, device='cpu', overrides=dict(aircraft_model=kind, controller='fcs'))
    env.reset()
    pilot = cf.make_pilot(SPEC, env, 3)
    rec = []
    for t in range(SECONDS):
        env.step(pilot(env._obs()[env.learner].cpu(), t))
        rows = [2 * k for k in FIGHTS] + [2 * k + 1 for k in FIGHTS]
        rec.append(dict(t=t + 1, hd=env.target_heading[rows].double().clone(), cl=env.climb_cmd[rows].double().clone(),
                        vt=env.target_vt[rows].double().clone(), pos32=env.model.s[rows, :3].double().clone(),
                        pos64=env.model.s64[rows, :3].clone()))
    return rec, rows


a, rows = run('lag_f16')
b, _ = run('jsbsim')
print(f'{CONFIG} {SPEC}: rows {rows} (red of fights {FIGHTS}, then blue)')
for i, (x, y) in enumerate(zip(a, b)):
    dh = (x['hd'] - y['hd']).abs()
    d32 = (x['pos32'] - y['pos32']).abs().max(-1).values
    d64 = (x['pos64'] - y['pos64']).abs().max(-1).values
    if i % 5 == 0 or (dh > 0).any():
        print(f"t {x['t']:3d} s | d target heading (rad) " + ' '.join(f'{v:.1e}' for v in dh.tolist())
              + ' | d climb ' + ' '.join(f'{v:.1e}' for v in (x['cl'] - y['cl']).abs().tolist())
              + ' | d pos float32 (ft) ' + ' '.join(f'{v:.1e}' for v in d32.tolist())
              + ' | d pos float64 (ft) ' + ' '.join(f'{v:.1e}' for v in d64.tolist()))
