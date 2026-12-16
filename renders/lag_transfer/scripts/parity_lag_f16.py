"""
Does LAGF16 (envs/models/lag_f16.py, the PyTorch port) compute what JSBSim computes for LAG's F-16?

Several aircraft start from the same states in JSBSim (set up as LAG does, gear up, fbw-override on) and in the port,
and get the same command sequences (elevator, aileron, rudder, throttle; smooth random signals). Reports the largest
differences of the main properties after the first step, and the drift of the flight path over time.
    python renders/lag_transfer/scripts/parity_lag_f16.py [seconds] [device] [fuel lb per tank, e.g. 3486,3486]
The optional fuel sets the starting contents of the tanks on both (JSBSim: propulsion/tank[i]/contents-lbs before
RunIC; port: LAGF16(tank_contents=...)); without it both use LAG's f16.xml (1,500 lb in each internal tank).
"""
import math
import os
import sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'envs'))
from models.jsbsim_f16_model import LAG_DATA, _quiet  # noqa: E402
from models.lag_f16 import LAGF16  # noqa: E402
import jsbsim  # noqa: E402

SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
DEV = sys.argv[2] if len(sys.argv) > 2 else 'cpu'
FUEL = [float(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else None
STARTS = [(15000.0, 600.0, 0.0), (25000.0, 700.0, 30.0), (32000.0, 800.0, 200.0), (20000.0, 500.0, 300.0)]   # alt ft, speed ft/s, heading deg
CMD = ('fcs/elevator-cmd-norm', 'fcs/aileron-cmd-norm', 'fcs/rudder-cmd-norm', 'fcs/throttle-cmd-norm')
PROPS = ['position/lat-geod-rad', 'position/long-gc-rad', 'position/h-sl-ft', 'attitude/phi-rad', 'attitude/theta-rad',
         'attitude/psi-rad', 'velocities/u-fps', 'velocities/v-fps', 'velocities/w-fps', 'velocities/p-rad_sec',
         'velocities/q-rad_sec', 'velocities/r-rad_sec', 'aero/alpha-rad', 'aero/beta-rad', 'velocities/mach',
         'aero/qbar-psf', 'fcs/elevator-pos-rad', 'fcs/aileron-pos-rad', 'fcs/rudder-pos-rad', 'fcs/lef-pos-rad',
         'fcs/flaperon-mix-rad', 'propulsion/engine/thrust-lbs', 'forces/fbx-aero-lbs', 'forces/fbz-aero-lbs',
         'moments/l-aero-lbsft', 'moments/m-aero-lbsft', 'moments/n-aero-lbsft', 'accelerations/n-pilot-z-norm',
         'inertia/weight-lbs', 'velocities/vc-kts']


def commands(steps, k, seed):
    """Smooth random commands: piecewise-linear between random points every 0.5-2 s."""
    g = np.random.default_rng(seed)
    out = np.zeros((steps, k, 4))
    for j in range(k):
        for c, (lo, hi) in enumerate(((-0.4, 0.25), (-0.5, 0.5), (-0.3, 0.3), (0.3, 0.9))):
            t, pts = 0, []
            while t < steps:
                pts.append((t, g.uniform(lo, hi)))
                t += int(g.uniform(30, 120))
            pts.append((steps, g.uniform(lo, hi)))
            ts, vs = zip(*pts)
            out[:, j, c] = np.interp(np.arange(steps), ts, vs)
    out[:60] = out[60]          # hold the first second still
    return out


def jsb(alt, speed, psi):
    with _quiet():
        f = jsbsim.FGFDMExec(LAG_DATA)
        f.set_debug_level(0)
        f.load_model('f16')
    f.set_dt(1 / 60)
    for key, val in {'ic/long-gc-deg': 120.0, 'ic/lat-geod-deg': 60.0, 'ic/h-sl-ft': alt, 'ic/psi-true-deg': psi,
                     'ic/u-fps': speed, 'ic/v-fps': 0.0, 'ic/w-fps': 0.0, 'ic/p-rad_sec': 0.0, 'ic/q-rad_sec': 0.0,
                     'ic/r-rad_sec': 0.0, 'ic/roc-fpm': 0.0, 'ic/terrain-elevation-ft': 0.0}.items():
        f[key] = val
    for k, lbs in enumerate(FUEL or []):
        f[f'propulsion/tank[{k}]/contents-lbs'] = lbs
    assert f.run_ic()
    p = f.get_propulsion()
    for k in range(p.get_num_engines()):
        p.get_engine(k).init_running()
    p.get_steady_state()
    f['gear/gear-cmd-norm'] = 0.0
    f['gear/gear-pos-norm'] = 0.0
    f['fcs/fbw-override'] = 1.0
    return f


def main():
    k = len(STARTS)
    steps = round(SECONDS * 60)
    cmd = commands(steps, k, 0)
    fdms = [jsb(*s) for s in STARTS]
    port = LAGF16(k, DEV, tank_contents=FUEL)
    st = {p: torch.tensor([f[p] for f in fdms], dtype=torch.float64) for p in
          ('position/lat-geod-rad', 'position/long-gc-rad', 'position/h-sl-ft', 'attitude/phi-rad', 'attitude/theta-rad',
           'attitude/psi-rad', 'velocities/u-fps', 'velocities/v-fps', 'velocities/w-fps', 'velocities/p-rad_sec',
           'velocities/q-rad_sec', 'velocities/r-rad_sec')}
    port.reset(torch.ones(k, dtype=torch.bool, device=DEV), *st.values())
    port.bus['fcs/fbw-override'] = torch.ones(k, dtype=torch.float64, device=DEV)
    for key in ('gear/gear-cmd-norm', 'gear/gear-pos-norm'):
        port.bus[key] = torch.zeros(k, dtype=torch.float64, device=DEV)

    def port_props():
        b, L = port.bus, port.loc
        phi, theta, psi = port.euler
        d = {'position/lat-geod-rad': L['lat'], 'position/long-gc-rad': L['lon'], 'position/h-sl-ft': L['alt'],
             'attitude/phi-rad': phi, 'attitude/theta-rad': theta, 'attitude/psi-rad': psi,
             'velocities/u-fps': port.uvw[:, 0], 'velocities/v-fps': port.uvw[:, 1], 'velocities/w-fps': port.uvw[:, 2],
             'velocities/p-rad_sec': port.pqr[:, 0], 'velocities/q-rad_sec': port.pqr[:, 1], 'velocities/r-rad_sec': port.pqr[:, 2],
             'inertia/weight-lbs': port.weight}
        return {p: (d[p] if p in d else b.get(p)).detach().cpu().numpy() for p in PROPS}

    first = None
    drift = []
    for i in range(steps):
        for j, f in enumerate(fdms):
            for c, name in enumerate(CMD):
                f[name] = float(cmd[i, j, c])
            f.run()
        for c, name in enumerate(CMD):
            port.bus[name] = torch.tensor(cmd[i, :, c], dtype=torch.float64, device=DEV)
        port.step()
        a = port_props()
        b = {p: np.array([f[p] for f in fdms]) for p in PROPS}
        if first is None:
            first = {p: np.abs(a[p] - b[p]).max() for p in PROPS}
            first_scale = {p: np.abs(b[p]).max() for p in PROPS}
        if (i + 1) % 60 == 0:
            R = 20925646.0
            dn = (a['position/lat-geod-rad'] - b['position/lat-geod-rad']) * R
            de = (a['position/long-gc-rad'] - b['position/long-gc-rad']) * R * np.cos(b['position/lat-geod-rad'])
            dh = a['position/h-sl-ft'] - b['position/h-sl-ft']
            dpsi = np.degrees(np.angle(np.exp(1j * (a['attitude/psi-rad'] - b['attitude/psi-rad']))))
            drift.append(((i + 1) / 60, np.sqrt(dn ** 2 + de ** 2 + dh ** 2).max(), np.abs(dh).max(),
                          np.abs(a['velocities/u-fps'] - b['velocities/u-fps']).max(), np.abs(dpsi).max(),
                          np.abs(np.degrees(a['attitude/theta-rad'] - b['attitude/theta-rad'])).max(),
                          np.abs(np.degrees(a['attitude/phi-rad'] - b['attitude/phi-rad'])).max()))
    print(f'{k} aircraft, {SECONDS:.0f} s, port on {DEV}, fuel per tank {FUEL or "from f16.xml"}')
    print('after the first step: largest |port - JSBSim| (and the size of the value)')
    for p in PROPS:
        print(f'  {p:32s} {first[p]:11.3e}   ({first_scale[p]:.4g})')
    print('drift over time (worst aircraft): t s | position ft | altitude ft | u ft/s | heading deg | pitch deg | roll deg')
    for row in drift:
        if row[0] in (1, 2, 5, 10, 20, 30, 60, 90, 120, 180, 240, 300) or row is drift[-1]:
            print('  ' + ' | '.join(f'{x:10.4g}' for x in row))


if __name__ == '__main__':
    main()
