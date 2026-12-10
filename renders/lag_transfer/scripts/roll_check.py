"""
Roll response of both F-16s under F16FlightControl's inner layer: a roll-rate command step held 1.5 s (wings level
g command), at three flight conditions. Prints the time to reach 90% of the command, the peak, and the bank after 1 s.
    python renders/lag_transfer/scripts/roll_check.py [key=value ...]     (overrides for both, e.g. aileron_mach_comp=false)
"""
import math
import os
import sys
import torch
import yaml
HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'envs'))
from models.F16_model import F16Model  # noqa: E402
from models.jsbsim_f16_model import JSBSimF16Model  # noqa: E402
from models.F16.F16_fcs import F16FlightControl  # noqa: E402
from utils.utils import parse_config  # noqa: E402

OVERRIDES = {k: yaml.safe_load(v) for k, v in (x.split('=', 1) for x in sys.argv[1:] if '=' in x)}
CONDS = [(500.0, 12000.0), (700.0, 25000.0), (800.0, 20000.0)]
for rate in (90.0, 180.0):
    for kind in ('nlplant', 'jsbsim'):
        cfg = parse_config('bvr_selfplay')
        for k, v in OVERRIDES.items():
            setattr(cfg, k, v)
        n = len(CONDS)
        m = JSBSimF16Model(cfg, n, 'cpu') if kind == 'jsbsim' else F16Model(cfg, n, 'cpu', None)
        s = torch.zeros((n, 12)); s[:, 2] = torch.tensor([a for _, a in CONDS]); s[:, 6] = torch.tensor([v for v, _ in CONDS])
        m.set_state(torch.ones(n, dtype=torch.bool), s, torch.zeros((n, 5)))
        fcs = F16FlightControl(n, 'cpu', m.dt)
        v0 = s[:, 6].clone()
        trace, bank1 = [], None
        for k in range(round(5.5 / m.dt)):
            t = k * m.dt
            if t < 4.0:
                a = fcs.action(m, torch.zeros(n), torch.zeros(n), v0)
            else:
                a = fcs.stick_action(m, torch.ones(n), torch.full((n,), math.radians(rate)), fcs.int_v.clamp(0, 1))
            m.update(a)
            if t >= 4.0:
                trace.append(torch.rad2deg(m.s[:, 9]).clone())
            if abs(t - 5.0) < m.dt / 2:
                bank1 = torch.rad2deg(m.s[:, 3]).clone()
        tr = torch.stack(trace)
        for i, (v, alt) in enumerate(CONDS):
            hit = tr[:, i] >= 0.9 * rate
            t90 = float(hit.float().argmax()) * m.dt if hit.any() else float('nan')
            print(f"{rate:4.0f} deg/s {kind:8s} {v:4.0f} ft/s {alt:6.0f} ft: 90% at {t90:4.2f} s, peak {float(tr[:, i].max()):6.1f} deg/s, bank after 1 s {float(bank1[i]):6.1f} deg")
