"""
E1 of renders/lag_transfer/EXPERIMENT_PLAN.md: does the lag_f16 port fly LAG's JSBSim F-16 over the whole envelope,
on the CPU and on the GPU?

N aircraft start spread over altitude, speed and heading, and get the same open-loop command sequences (elevator,
aileron, rudder, throttle; smooth random, full range, so they reach the AoA limit, high g, low speed, afterburner and
fuel burn) in JSBSim (set up as LAG does, gear up, fbw-override on, as parity_lag_f16.py), in the port on the CPU and
in the port on the GPU. Every second it records each aircraft's state in all three; at the end it reports the drift
(worst and 90th percentile over aircraft still in the model's range) for port-CPU vs JSBSim, port-GPU vs JSBSim and
port-CPU vs port-GPU, and which part of the envelope was flown (AoA, Mach, altitude, load factor).

    python renders/lag_transfer/robust/scripts/parity_wide.py [aircraft=64] [seconds=300] [seed=0] [fbw=1] [fuel=3486,3486] [out=<.pt>]
fuel: starting fuel per tank (lb) on both sides (default: f16.xml, 1,500 lb in each internal tank).
fbw=1: fcs/fbw-override 1 (commands go to the surfaces, as parity_lag_f16.py); fbw=0: through the F-16's flight
control laws, as LAG's tasks fly (HeadingTask and the combat tasks leave fbw-override at 0).
An aircraft is left out from the second JSBSim reports it below 1,000 ft or a NaN state.
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', '..', 'envs'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'scripts'))
from models.lag_f16 import LAGF16  # noqa: E402

opts = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
_argv, sys.argv = sys.argv, sys.argv[:1]          # parity_lag_f16 reads its own arguments when imported
import parity_lag_f16 as P  # noqa: E402
sys.argv = _argv
N, SECONDS, SEED = int(opts.get('aircraft', 64)), float(opts.get('seconds', 300)), int(opts.get('seed', 0))
FBW_OVERRIDE = float(opts.get('fbw', 1))
FUEL = [float(x) for x in opts['fuel'].split(',')] if 'fuel' in opts else None
P.FUEL = FUEL                                     # P.jsb sets the JSBSim tanks from it before RunIC
OUT = opts.get('out', os.path.join(HERE, '..', 'results', 'plan', 'E1',
                                   f'parity_wide_{N}x{SECONDS:.0f}s_seed{SEED}_fbw{FBW_OVERRIDE:.0f}.pt'))
STATE = ('position/lat-geod-rad', 'position/long-gc-rad', 'position/h-sl-ft', 'attitude/phi-rad', 'attitude/theta-rad',
         'attitude/psi-rad', 'velocities/u-fps', 'velocities/v-fps', 'velocities/w-fps', 'velocities/p-rad_sec',
         'velocities/q-rad_sec', 'velocities/r-rad_sec')
REC = ('aero/alpha-rad', 'velocities/mach', 'accelerations/n-pilot-z-norm', 'propulsion/engine/thrust-lbs',
       'inertia/weight-lbs')
R_FT = 20925646.0


def commands(steps, k, seed):
    """Smooth random commands, piecewise linear between random points every 0.5-3 s, over the full range: elevator
    -1..0.6 (nose up is negative), aileron and rudder -1..1, throttle 0.1..0.9 (LAG's lever limit)."""
    g = np.random.default_rng(seed)
    out = np.zeros((steps, k, 4))
    for j in range(k):
        for c, (lo, hi) in enumerate(((-1.0, 0.6), (-1.0, 1.0), (-1.0, 1.0), (0.1, 0.9))):
            t, pts = 0, []
            while t < steps:
                pts.append((t, g.uniform(lo, hi)))
                t += int(g.uniform(30, 180))
            pts.append((steps, g.uniform(lo, hi)))
            ts, vs = zip(*pts)
            out[:, j, c] = np.interp(np.arange(steps), ts, vs)
    out[:60] = out[60]
    return out


def port_state(port):
    phi, theta, psi = port.euler
    L, b = port.loc, port.bus
    d = {'position/lat-geod-rad': L['lat'], 'position/long-gc-rad': L['lon'], 'position/h-sl-ft': L['alt'],
         'attitude/phi-rad': phi, 'attitude/theta-rad': theta, 'attitude/psi-rad': psi,
         'velocities/u-fps': port.uvw[:, 0], 'velocities/v-fps': port.uvw[:, 1], 'velocities/w-fps': port.uvw[:, 2],
         'velocities/p-rad_sec': port.pqr[:, 0], 'velocities/q-rad_sec': port.pqr[:, 1],
         'velocities/r-rad_sec': port.pqr[:, 2], 'inertia/weight-lbs': port.weight}
    return np.stack([(d[p] if p in d else b.get(p)).detach().cpu().double().numpy() for p in STATE + REC], -1)


def make_port(dev, fdms):
    k = len(fdms)
    port = LAGF16(k, dev, tank_contents=P.FUEL)
    st = [torch.tensor([f[p] for f in fdms], dtype=torch.float64) for p in STATE]
    port.reset(torch.ones(k, dtype=torch.bool, device=dev), *st)
    port.bus['fcs/fbw-override'] = torch.full((k,), FBW_OVERRIDE, dtype=torch.float64, device=dev)
    for key in ('gear/gear-cmd-norm', 'gear/gear-pos-norm'):
        port.bus[key] = torch.zeros(k, dtype=torch.float64, device=dev)
    return port


def gap(a, b):
    """Position (ft), heading / pitch / roll (deg) and u (ft/s) differences, per aircraft, at one record."""
    dn = (a[:, 0] - b[:, 0]) * R_FT
    de = (a[:, 1] - b[:, 1]) * R_FT * np.cos(b[:, 0])
    dh = a[:, 2] - b[:, 2]
    ang = lambda i: np.abs(np.degrees(np.angle(np.exp(1j * (a[:, i] - b[:, i])))))
    return np.stack([np.sqrt(dn ** 2 + de ** 2 + dh ** 2), ang(5), ang(4), ang(3), np.abs(a[:, 6] - b[:, 6])], -1)


def main():
    g = np.random.default_rng(1000 + SEED)
    starts = np.stack([g.uniform(8000, 38000, N), g.uniform(400, 880, N), g.uniform(0, 360, N)], -1)
    steps = round(SECONDS * 60)
    cmd = commands(steps, N, SEED)
    fdms = [P.jsb(*s) for s in starts]
    for f in fdms:
        f['fcs/fbw-override'] = FBW_OVERRIDE
    ports = {dev: make_port(dev, fdms) for dev in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu'])}
    rec = {name: [] for name in ['jsbsim'] + list(ports)}
    for i in range(steps):
        for j, f in enumerate(fdms):
            for c, name in enumerate(P.CMD):
                f[name] = float(cmd[i, j, c])
            f.run()
        for dev, port in ports.items():
            for c, name in enumerate(P.CMD):
                port.bus[name] = torch.tensor(cmd[i, :, c], dtype=torch.float64, device=dev)
            port.step()
        if (i + 1) % 60 == 0:
            rec['jsbsim'].append(np.array([[f[p] for p in STATE + REC] for f in fdms]))
            for dev, port in ports.items():
                rec[dev].append(port_state(port))
    rec = {k: np.stack(v) for k, v in rec.items()}                    # (T, N, props)
    J = rec['jsbsim']
    bad = (J[:, :, 2] < 1000) | ~np.isfinite(J).all(-1)
    out_t = np.where(bad.any(0), bad.argmax(0), len(J))               # first second out of range
    valid = np.arange(len(J))[:, None] < out_t[None, :]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    torch.save(dict(rec=rec, starts=starts, valid=valid, seconds=SECONDS, seed=SEED), OUT)

    lines = [f'E1 parity_wide: {N} aircraft, {SECONDS:.0f} s, seed {SEED}, fbw-override {FBW_OVERRIDE:.0f}, devices {list(ports)}; '
             f'{int((out_t < len(J)).sum())} aircraft left the range before the end (below 1,000 ft or NaN in JSBSim)']
    a_deg = np.degrees(J[:, :, len(STATE)])[valid]
    mach, nz, alt = J[:, :, len(STATE) + 1][valid], J[:, :, len(STATE) + 2][valid], J[:, :, 2][valid]
    lines.append('envelope flown (JSBSim, 1 s samples, 1st / 50th / 99th percentile and max): '
                 f'AoA deg {np.percentile(a_deg, 1):.1f} / {np.median(a_deg):.1f} / {np.percentile(a_deg, 99):.1f} / {a_deg.max():.1f}; '
                 f'Mach {np.percentile(mach, 1):.2f} / {np.median(mach):.2f} / {np.percentile(mach, 99):.2f} / {mach.max():.2f}; '
                 f'n-pilot-z g {np.percentile(nz, 1):.1f} / {np.median(nz):.1f} / {np.percentile(nz, 99):.1f} / {nz.min():.1f}; '
                 f'altitude kft {np.percentile(alt, 1) / 1e3:.1f} / {np.median(alt) / 1e3:.1f} / {np.percentile(alt, 99) / 1e3:.1f}')
    lines.append('worst / 90th percentile over aircraft still in range: position ft | heading deg | pitch deg | roll deg | u ft/s')
    pairs = [(d, 'jsbsim') for d in ports] + ([('cpu', 'cuda')] if 'cuda' in ports else [])
    for x, y in pairs:
        lines.append(f'  port-{x} vs {y if y == "jsbsim" else "port-" + y}:')
        for s in sorted({1, 5, 10, 20, 30, 45, 60, 120, 180, 240, 300, int(SECONDS)}):
            if s > len(J):
                continue
            m = valid[s - 1]
            if not m.any():                                        # every aircraft has left the range by then
                lines.append(f'    {s:4d} s (  0 aircraft): -')
                continue
            gp = gap(rec[x][s - 1][m], rec[y][s - 1][m])
            lines.append(f'    {s:4d} s ({m.sum():3d} aircraft): ' + ' | '.join(
                f'{gp[:, c].max():9.3g} / {np.percentile(gp[:, c], 90):9.3g}' for c in range(5)))
    text = '\n'.join(lines)
    print(text)
    open(os.path.splitext(OUT)[0] + '.txt', 'w').write(text + '\n')
    print('saved', OUT)


if __name__ == '__main__':
    main()
