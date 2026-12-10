"""
Performance of NeuralPlane's F-16 and LAG's JSBSim F-16 side by side, over altitude and speed. No training involved.

For every altitude and speed, each aircraft is flown by F16FlightControl through three tests:
    trim    hold level flight at that speed for 25 s; thrust and angle of attack it settles at (thrust needed)
    accel   after the trim, full throttle while holding level for 8 s; thrust and acceleration over its last 4 s
    pull    after the trim, wings level, command 9 g for 3 s; the g held over its last 2 s (lift at the AoA limit)

    python renders/lag_transfer/scripts/perf_map.py [key=value ...]     (config overrides for both, e.g. gear_down=false)
Prints a table and saves the raw numbers to perf_map[_overrides].pt for fitting.
"""
import math
import os
import sys
import torch
import yaml

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'envs'))
from models.F16_model import F16Model  # noqa: E402
from models.jsbsim_f16_model import JSBSimF16Model  # noqa: E402
from models.F16.F16_fcs import F16FlightControl  # noqa: E402
from utils.utils import parse_config  # noqa: E402

ALTS = [10000.0, 20000.0, 30000.0, 36000.0]
SPEEDS = [500.0, 600.0, 700.0, 800.0]
OVERRIDES = {k: yaml.safe_load(v) for k, v in (x.split('=', 1) for x in sys.argv[1:] if '=' in x)}
G = 32.174


def run(kind, test):
    """test: 'accel' or 'pull'. Both start with the same 25 s level trim."""
    cfg = parse_config('bvr_selfplay')
    for key, value in OVERRIDES.items():
        setattr(cfg, key, value)
    grid = [(a, v) for a in ALTS for v in SPEEDS]
    n = len(grid)
    model = JSBSimF16Model(cfg, n, 'cpu') if kind == 'jsbsim' else F16Model(cfg, n, 'cpu', None)
    s = torch.zeros((n, 12))
    s[:, 2] = torch.tensor([a for a, _ in grid])
    s[:, 6] = torch.tensor([v for _, v in grid])
    s[:, 7] = s[:, 4] = 0.05
    u = torch.zeros((n, 5))
    u[:, 0] = 5000.0
    if kind == 'jsbsim':
        model.set_state(torch.ones(n, dtype=torch.bool), s, u)
    else:
        model.s, model.u, model.recent_s, model.recent_u = s.clone(), u.clone(), s.clone(), u.clone()
    fcs = F16FlightControl(n, 'cpu', model.dt)
    v0, zero = s[:, 6].clone(), torch.zeros(n)
    dt = model.dt
    out = {k: torch.zeros(n) for k in ('T_trim', 'a_trim', 'v_err', 'T_full', 'accel', 'nz_hold', 'a_pull')}
    end = 25.0 + (8.0 if test == 'accel' else 3.0)
    with torch.no_grad():
        for k in range(round(end / dt)):
            t = k * dt
            if t < 25.0:
                action = fcs.action(model, zero, zero, v0)
            elif test == 'accel':
                action = fcs.action(model, zero, zero, torch.full((n,), 2000.0))      # full throttle, level
            else:
                action = fcs.stick_action(model, torch.full((n,), 9.0), -2.0 * model.s[:, 3], fcs.int_v.clamp(0, 1))
            v_before = model.s[:, 6].clone()
            model.update(action)
            if 20.0 <= t < 25.0:
                out['T_trim'] += model.u[:, 0] * dt / 5
                out['a_trim'] += model.s[:, 7] * dt / 5
                out['v_err'] += (model.s[:, 6] - v0) * dt / 5
            if test == 'accel' and t >= 29.0:                        # thrust settled: the last 4 s
                out['T_full'] += model.u[:, 0] * dt / 4
                out['accel'] += (model.s[:, 6] - v_before) / 4
            if test == 'pull' and t >= 26.0:                         # the last 2 s of the pull
                out['nz_hold'] += fcs.nz * dt / 2
                out['a_pull'] += model.s[:, 7] * dt / 2
    out['a_trim'] *= 180 / math.pi
    out['a_pull'] *= 180 / math.pi
    out['grid'] = grid
    return out


def merged(kind):
    a, p = run(kind, 'accel'), run(kind, 'pull')
    a['nz_hold'], a['a_pull'] = p['nz_hold'], p['a_pull']
    return a


def main():
    res = {kind: merged(kind) for kind in ('nlplant', 'jsbsim')}
    a, b = res['nlplant'], res['jsbsim']
    lines = [f"config overrides: {OVERRIDES or 'none'}   (each cell: NeuralPlane / LAG)"]
    lines.append(f"{'alt ft':>7s} {'ft/s':>5s} | {'level thrust lb':>15s} {'speed err':>10s} {'trim AoA':>11s} | {'full thrust lb':>15s} {'accel ft/s2':>12s} | {'9 g pull: g held':>16s} {'AoA':>11s}")
    for i, (alt, v) in enumerate(a['grid']):
        lines.append(f"{alt:7.0f} {v:5.0f} | {a['T_trim'][i]:7.0f}/{b['T_trim'][i]:<7.0f} {a['v_err'][i]:+4.0f}/{b['v_err'][i]:<+5.0f} {a['a_trim'][i]:5.1f}/{b['a_trim'][i]:<5.1f} | "
              f"{a['T_full'][i]:7.0f}/{b['T_full'][i]:<7.0f} {a['accel'][i]:5.1f}/{b['accel'][i]:<6.1f} | {a['nz_hold'][i]:7.2f}/{b['nz_hold'][i]:<8.2f} {a['a_pull'][i]:5.1f}/{b['a_pull'][i]:<5.1f}")
    suffix = ''.join(f'_{k}-{os.path.splitext(os.path.basename(str(v)))[0]}' for k, v in OVERRIDES.items())
    torch.save(res, os.path.join(os.path.dirname(HERE), f'perf_map{suffix}.pt'))
    print('\n'.join(lines))
    with open(os.path.join(os.path.dirname(HERE), f'perf_map{suffix}.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
