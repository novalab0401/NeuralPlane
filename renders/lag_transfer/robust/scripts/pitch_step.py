"""
g step response of LAG's F-16 (JSBSim) under F16FlightControl variants, measured with an independent, unfiltered
load-factor meter (a second F16FlightControl used only for _measure), so a filter inside the controller can't hide
overshoot. Wings level for 4 s, then a g step held 3 s, at three flight conditions.
    python renders/lag_transfer/robust/scripts/pitch_step.py <name> [model=jsbsim|lag_f16] [key=value ...]
Appends to robust/results/pitch_step.txt.
"""
import os
import sys
import torch
import yaml
HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', '..', 'envs'))
from utils.utils import parse_config  # noqa: E402
from models.F16.F16_fcs import F16FlightControl  # noqa: E402

NAME = sys.argv[1]
P = {k: yaml.safe_load(v) for k, v in (x.split('=', 1) for x in sys.argv[2:] if '=' in x)}
MODEL = P.pop('model', 'jsbsim')
CONDS = [(500.0, 12000.0), (700.0, 25000.0), (800.0, 20000.0)]
lines = []
for g in (3.0, 5.0):
    cfg = parse_config('bvr_dodge')
    n = len(CONDS)
    if MODEL == 'jsbsim':
        from models.jsbsim_f16_model import JSBSimF16Model
        m = JSBSimF16Model(cfg, n, 'cpu')
    else:
        from models.lag_f16 import LAGF16Model
        m = LAGF16Model(cfg, n, 'cpu')
    s = torch.zeros((n, 12), dtype=torch.float64)
    s[:, 2] = torch.tensor([a for _, a in CONDS])
    s[:, 6] = torch.tensor([v for v, _ in CONDS])
    m.set_state(torch.ones(n, dtype=torch.bool), s, torch.zeros((n, 5)))
    fcs = F16FlightControl(n, 'cpu', m.dt, P)
    meter = F16FlightControl(n, 'cpu', m.dt, {'measure_float64': True})
    v0 = s[:, 6].float().clone()
    nz = []
    for k in range(round(7.0 / m.dt)):
        t = k * m.dt
        with torch.no_grad():
            if t < 4.0:
                a = fcs.action(m, torch.zeros(n), torch.zeros(n), v0)
            else:
                a = fcs.stick_action(m, torch.full((n,), g), -2.0 * m.s[:, 3], fcs.int_v.clamp(0, 1))
            m.update(a)
        meter._measure(meter._state(m))
        if t >= 4.0:
            nz.append(meter.nz.clone())
    nz = torch.stack(nz)
    # a 0.1 s moving average takes the 1/60 s differencing noise out of the meter itself
    w = round(0.1 / m.dt)
    sm = torch.stack([nz[max(0, i - w + 1): i + 1].mean(0) for i in range(len(nz))])
    for i, (v, alt) in enumerate(CONDS):
        hit = sm[:, i] >= 1 + 0.9 * (g - 1)
        t90 = float(hit.float().argmax()) * m.dt if hit.any() else float('nan')
        peak = float(sm[:, i].max())
        last = float(sm[-round(1.0 / m.dt):, i].mean())
        lines.append(f"{g:.0f} g {v:.0f} ft/s {alt:.0f} ft: 90% {t90:.2f} s peak {peak:.2f} g overshoot {peak - last:+.2f} g held {last:.2f} g")
out = f"{NAME:18s} {MODEL:7s} {P or '{}'}\n" + '\n'.join('    ' + x for x in lines)
print(out)
with open(os.path.join(os.path.dirname(HERE), 'results', 'pitch_step.txt'), 'a') as f:
    f.write(out + '\n')
