"""
Pitch (g) response of both F-16s under F16FlightControl's inner layer: wings level, a g command step from 1 g held
3 s, at three flight conditions. Prints the time to 90% of the step, the peak g, the g held over the last second,
and the largest AoA.
    python renders/lag_transfer/scripts/pitch_check.py [key=value ...]     (F16FlightControl parameters, e.g. n_tau=0.3)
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

PARAMS = {k: yaml.safe_load(v) for k, v in (x.split('=', 1) for x in sys.argv[1:] if '=' in x)}
CONDS = [(500.0, 12000.0), (700.0, 25000.0), (800.0, 20000.0)]
for g in (3.0, 5.0):
    for kind in ('nlplant', 'jsbsim'):
        cfg = parse_config('bvr_selfplay')
        n = len(CONDS)
        m = JSBSimF16Model(cfg, n, 'cpu') if kind == 'jsbsim' else F16Model(cfg, n, 'cpu', None)
        s = torch.zeros((n, 12)); s[:, 2] = torch.tensor([a for _, a in CONDS]); s[:, 6] = torch.tensor([v for v, _ in CONDS])
        m.set_state(torch.ones(n, dtype=torch.bool), s, torch.zeros((n, 5)))
        fcs = F16FlightControl(n, 'cpu', m.dt, PARAMS)
        v0 = s[:, 6].clone()
        nz, aoa = [], []
        for k in range(round(7.0 / m.dt)):
            t = k * m.dt
            if t < 4.0:
                a = fcs.action(m, torch.zeros(n), torch.zeros(n), v0)
            else:
                a = fcs.stick_action(m, torch.full((n,), g), -2.0 * m.s[:, 3], fcs.int_v.clamp(0, 1))
            m.update(a)
            if t >= 4.0:
                nz.append(fcs.nz.clone()); aoa.append(torch.rad2deg(m.s[:, 7]).clone())
        nz, aoa = torch.stack(nz), torch.stack(aoa)
        last = round(1.0 / m.dt)
        for i, (v, alt) in enumerate(CONDS):
            hit = nz[:, i] >= 1 + 0.9 * (g - 1)
            t90 = float(hit.float().argmax()) * m.dt if hit.any() else float('nan')
            print(f"{g:3.0f} g {kind:8s} {v:4.0f} ft/s {alt:6.0f} ft: 90% at {t90:4.2f} s, peak {float(nz[:, i].max()):5.2f} g, "
                  f"last 1 s {float(nz[-last:, i].mean()):5.2f} g, max AoA {float(aoa[:, i].max()):5.1f}")
