"""
Does F100Engine (envs/models/F16/F100_engine.py) give the thrust of LAG's JSBSim F-16 engine?

JSBSim is run with the aircraft held still (integrators off), so only the engine changes. Compares steady thrust
over throttle at several altitudes and Mach numbers, and the thrust over time after throttle steps.
    python renders/lag_transfer/scripts/engine_check.py      (writes engine_check.txt)
"""
import os
import sys
import torch

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'envs'))
from models.jsbsim_f16_model import LAG_DATA, _quiet  # noqa: E402
from models.F16.F100_engine import F100Engine  # noqa: E402
import jsbsim  # noqa: E402

DT = 1 / 60


def jsbsim_engine(alt, mach, start, cmd, seconds):
    with _quiet():
        f = jsbsim.FGFDMExec(LAG_DATA)
        f.set_debug_level(0)
        f.load_model('f16')
    f.set_dt(DT)
    for k, v in {'ic/long-gc-deg': 120.0, 'ic/lat-geod-deg': 60.0, 'ic/h-sl-ft': alt, 'ic/psi-true-deg': 0.0,
                 'ic/mach': mach, 'ic/terrain-elevation-ft': 0.0}.items():
        f[k] = v
    f.run_ic()
    p = f.get_propulsion()
    p.get_engine(0).init_running()
    p.get_steady_state()
    for prop in ('rate/rotational', 'rate/translational', 'position/rotational', 'position/translational'):
        f['simulation/integrator/' + prop] = 0
    f['fcs/throttle-cmd-norm'] = start
    for _ in range(600):
        f.run()
    f['fcs/throttle-cmd-norm'] = cmd
    out = []
    for _ in range(round(seconds / DT)):
        f.run()
        out.append(f['propulsion/engine/thrust-lbs'])
    with _quiet():
        del f
    return out


def ours(alt, mach, start, cmd, seconds):
    e = F100Engine(1, 'cpu', throttle_max=1.0)        # commands below are the JSBSim lever itself
    m, a = torch.tensor([mach]), torch.tensor([alt])
    for _ in range(600):
        e.step(torch.tensor([start]), m, a, DT)
    return [float(e.step(torch.tensor([cmd]), m, a, DT)) for _ in range(round(seconds / DT))]


lines = ['steady thrust (lb) after 10 s at each throttle lever position 0, 0.1, ..., 1.0 (LAG allows up to 0.9)']
worst = 0.0
for alt, mach in ((0, 0.4), (10000, 0.5), (20000, 0.6), (30000, 0.8), (36000, 0.9), (40000, 0.7)):
    j = [jsbsim_engine(alt, mach, 0.0, c / 10, 10)[-1] for c in range(11)]
    o = [ours(alt, mach, 0.0, c / 10, 10)[-1] for c in range(11)]
    worst = max(worst, max(abs(x - y) for x, y in zip(j, o)))
    lines.append(f"{alt:6d} ft M{mach:.1f} JSBSim: " + ' '.join(f'{x:6.0f}' for x in j))
    lines.append(f"{'':12s} ours:   " + ' '.join(f'{x:6.0f}' for x in o))
lines.append(f'largest steady difference: {worst:.0f} lb')
lines.append('')
lines.append('thrust over time after a lever step, 20,000 ft M0.6 (JSBSim / ours)')
for start, cmd in ((0.0, 0.5), (0.0, 0.9), (0.9, 0.0), (0.25, 0.45)):
    j, o = jsbsim_engine(20000, 0.6, start, cmd, 6), ours(20000, 0.6, start, cmd, 6)
    lines.append(f"{start:.2f} -> {cmd:.2f}: " + ', '.join(f'{k * DT:.1f}s {j[k - 1]:.0f}/{o[k - 1]:.0f}' for k in (6, 30, 60, 120, 180, 240, 360)))
text = '\n'.join(lines)
print(text)
with open(os.path.join(os.path.dirname(HERE), 'engine_check.txt'), 'w') as f:
    f.write(text + '\n')
