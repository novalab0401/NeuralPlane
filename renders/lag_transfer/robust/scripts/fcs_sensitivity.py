"""
How sensitive is the closed loop (F16FlightControl + LAG's F-16) to a tiny difference, and how well does it track?

Each scenario flies one aircraft twice, the second started 1e-6 ft/s faster (float64), with the same sequence of
heading / climb-angle / speed targets (a new random target every 8 s, from the BVR policy's option lists). Reports:
  sensitivity: median and 90th percentile, over scenarios, of the bank-angle and position difference between the two
               runs at several times (smaller = a tiny difference grows less)
  tracking:    mean |heading error|, |climb-angle error|, |speed error| (first run, last 2 s of each 8 s target)
  activity:    aileron and rudder direction reversals per second, larger than 0.2 deg (chatter)
  limits:      largest AoA, any non-finite state
    python renders/lag_transfer/robust/scripts/fcs_sensitivity.py <name> [model=lag_f16|jsbsim] [n=32] [seconds=60]
        [cross] [key=value ...]
key=value pairs are F16FlightControl parameters (e.g. measure_float64=true nz_tau=0.05). 'cross' compares the port and
JSBSim (same start, no nudge) instead of a twin. Appends one line to robust/results/fcs_sensitivity.txt.
"""
import math
import os
import sys
import time
import torch
import yaml

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'envs'))
from utils.utils import parse_config  # noqa: E402
from models.F16.F16_fcs import F16FlightControl  # noqa: E402

args = [a for a in sys.argv[1:]]
NAME = args.pop(0)
opts = {k: yaml.safe_load(v) for k, v in (a.split('=', 1) for a in args if '=' in a)}
MODEL = opts.pop('model', 'lag_f16')
N = int(opts.pop('n', 32))
SECONDS = float(opts.pop('seconds', 60))
CROSS = 'cross' in args
FCS = opts
HEAD = [0, 30, -30, 60, -60, 90, -90, 135, -135, 180]
CLIMB = [-20, -10, 0, 10, 20]
SPEED = [600, 700, 800]
SEG = 8.0             # s per target


def make(kind):
    cfg = parse_config('bvr_dodge')
    if kind == 'jsbsim':
        from models.jsbsim_f16_model import JSBSimF16Model
        return JSBSimF16Model(cfg, N, 'cpu')
    from models.lag_f16 import LAGF16Model
    return LAGF16Model(cfg, N, 'cpu')


def main():
    g = torch.Generator().manual_seed(7)
    s = torch.zeros((N, 12), dtype=torch.float64)
    s[:, 2] = 15000 + 18000 * torch.rand(N, generator=g, dtype=torch.float64)
    s[:, 6] = 600 + 200 * torch.rand(N, generator=g, dtype=torch.float64)
    s[:, 5] = (torch.rand(N, generator=g, dtype=torch.float64) - 0.5) * 2 * math.pi
    u = torch.zeros((N, 5))
    u[:, 0] = 2000.0
    segs = int(SECONDS // SEG) + 1
    pick = lambda lst: torch.tensor(lst, dtype=torch.float32)[torch.randint(0, len(lst), (segs, N), generator=g)]
    dh, climb, speed = pick(HEAD), pick(CLIMB), pick(SPEED)

    kinds = ('lag_f16', 'jsbsim') if CROSS else (MODEL, MODEL)
    models = [make(k) for k in kinds]
    s2 = s.clone()
    if not CROSS:
        s2[:, 6] += 1e-6
    models[0].set_state(torch.ones(N, dtype=torch.bool), s, u)
    models[1].set_state(torch.ones(N, dtype=torch.bool), s2, u)
    fcs = [F16FlightControl(N, 'cpu', m.dt, FCS) for m in models]
    dt = models[0].dt
    steps = round(SECONDS / dt)
    marks = {round(t / dt): t for t in (1, 2, 5, 10, 20, 30, 60) if t <= SECONDS}
    out = {t: None for t in marks.values()}
    target_h = s[:, 5].float().clone()
    herr, cerr, verr = [], [], []
    prev_u = [None, None]
    rev = torch.zeros(2, N)              # aileron, rudder reversals (first run)
    last_d = torch.zeros(2, N)
    max_aoa = torch.zeros(N)
    bad = False
    t0 = time.time()
    for k in range(steps):
        seg = int(k * dt // SEG)
        if k % round(SEG / dt) == 0:
            target_h = (models[0].s[:, 5] + torch.deg2rad(dh[seg])).float()
        heading = target_h
        cl = torch.deg2rad(climb[seg])
        sp = speed[seg]
        for m, f in zip(models, fcs):
            with torch.no_grad():
                m.update(f.action(m, heading, cl, sp))
        st = models[0].s
        if not torch.isfinite(models[0].s).all() or not torch.isfinite(models[1].s).all():
            bad = True
        # tracking: the last 2 s of each target
        if (k * dt) % SEG >= SEG - 2.0:
            vel = F16FlightControl._velocity(st)
            herr.append(torch.rad2deg(torch.atan2(torch.sin(heading - st[:, 5]), torch.cos(heading - st[:, 5]))).abs())
            cerr.append((torch.rad2deg(torch.asin((vel[:, 2] / st[:, 6]).clamp(-1, 1))) - climb[seg]).abs())
            verr.append((st[:, 6] - sp).abs())
        cu = models[0].u[:, 2:4].T.clone()
        if prev_u[0] is not None:
            d = cu - prev_u[0]
            flip = (torch.sign(d) * torch.sign(last_d) < 0) & (d.abs() > 1e-9)
            big = (cu - prev_u[1]).abs() > 0.2 if prev_u[1] is not None else torch.zeros_like(flip)
            rev += (flip & big).float()
            if (flip & big).any():
                prev_u[1] = torch.where(flip & big, cu, prev_u[1])
            last_d = torch.where(d.abs() > 1e-9, d, last_d)
        else:
            prev_u[1] = cu.clone()
        prev_u[0] = cu
        max_aoa = torch.maximum(max_aoa, torch.rad2deg(st[:, 7]))
        if (k + 1) in marks:
            a, b = models[0], models[1]
            dphi = torch.rad2deg(torch.atan2(torch.sin(a.s[:, 3] - b.s[:, 3]), torch.cos(a.s[:, 3] - b.s[:, 3]))).abs()
            dpos = ((a.s[:, :3] - b.s[:, :3]).double() * 0.3048).norm(dim=-1)
            out[marks[k + 1]] = (dphi, dpos)
    q = lambda x, p: float(torch.quantile(x.double(), p))
    H, C, V = (torch.stack(x).float() for x in (herr, cerr, verr))
    line = (f"{NAME:28s} {'cross' if CROSS else MODEL + ' twin':13s} n={N} {SECONDS:.0f}s fcs={FCS or '{}'} | " +
            ' '.join(f"dphi@{t:g}s {q(v[0], 0.5):.1e}/{q(v[0], 0.9):.1e}" for t, v in out.items()) + ' | ' +
            ' '.join(f"dpos@{t:g}s {q(v[1], 0.5):.2f}/{q(v[1], 0.9):.1f}m" for t, v in out.items() if t >= 10) +
            f" | track hdg {float(H.mean()):.2f} deg climb {float(C.mean()):.2f} deg speed {float(V.mean()):.1f} ft/s"
            f" | ail rev/s {float(rev[0].mean()) / SECONDS:.2f} rud rev/s {float(rev[1].mean()) / SECONDS:.2f}"
            f" | max AoA {float(max_aoa.max()):.1f} deg | nonfinite {bad} | {time.time() - t0:.0f}s wall")
    print(line)
    res = os.path.join(os.path.dirname(HERE), 'results', 'fcs_sensitivity.txt')
    with open(res, 'a') as f:
        f.write(line + '\n')


if __name__ == '__main__':
    main()
