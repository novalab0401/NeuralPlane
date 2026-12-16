"""
Fuel starvation check for the lag_f16 port (2026-12-15, after adding FGTurbine's Off() on Starved to lag_f16.py).

N aircraft start with little fuel (<fuel> lb in each internal tank, set in JSBSim and in the port after the initial
condition), are flown by parity_long.py's pilot on JSBSim's state, and the port (CPU and GPU) gets the same commands
open loop, so the tanks run dry within the run. Reported per second: thrust, N2, fuel flow, tank contents and the
position gap port vs JSBSim, and the second each simulator's thrust drops to 0.

    python fuel_out_check.py [aircraft=16] [seconds=90] [fuel=150] [seed=0]
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.realpath(__file__))
LT = os.path.join(HERE, '..', '..')
sys.path.insert(0, os.path.join(LT, '..', '..', 'envs'))
sys.path.insert(0, os.path.join(LT, 'scripts'))
sys.path.insert(0, os.path.join(LT, 'robust', 'scripts'))
opts = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
_argv, sys.argv = sys.argv, sys.argv[:1]
import parity_wide as PW  # noqa: E402
import parity_long_closed as PLC  # noqa: E402
sys.argv = _argv
P = PW.P
PW.FBW_OVERRIDE = 0.0
N, SECONDS, FUEL, SEED = int(opts.get('aircraft', 16)), float(opts.get('seconds', 90)), float(opts.get('fuel', 150)), \
    int(opts.get('seed', 0))
OUT = os.path.join(HERE, '..', 'results', f'fuel_out_check_{N}x{SECONDS:.0f}s_fuel{FUEL:.0f}.txt')
PROPS = ('propulsion/engine/thrust-lbs', 'propulsion/engine/n2', 'propulsion/engine/fuel-flow-rate-pps',
         'propulsion/tank[0]/contents-lbs', 'propulsion/tank[1]/contents-lbs')


def main():
    g = np.random.default_rng(3000 + SEED)
    starts = np.stack([g.uniform(12000, 32000, N), g.uniform(500, 850, N), g.uniform(0, 360, N)], -1)
    steps = round(SECONDS * 60)
    h_t = PLC.schedule(steps, N, g, 10000, 35000, 20, 60)
    phi_t = PLC.schedule(steps, N, g, -75, 75, 4, 15)
    thr = PLC.schedule(steps, N, g, 0.6, 0.9, 10, 30)          # high power, so the fuel goes fast
    fdms = [P.jsb(*s) for s in starts]
    for f in fdms:
        f['fcs/fbw-override'] = 0.0
        f['propulsion/tank[0]/contents-lbs'] = FUEL
        f['propulsion/tank[1]/contents-lbs'] = FUEL
    ports = {dev: PW.make_port(dev, fdms) for dev in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu'])}
    for port in ports.values():
        port.tanks[:, 0] = FUEL
        port.tanks[:, 1] = FUEL
    T = int(SECONDS)
    rec = {k: np.zeros((T, N, 5)) for k in ['jsbsim'] + list(ports)}
    pos = {k: np.zeros((T, N)) for k in ports}
    pos_cc = np.zeros((T, N))                                          # port-cpu vs port-cuda, same code
    for i in range(steps):
        cmd = np.array([PLC.pilot(*[f[p] for p in PLC.PILOT_IN], h_t[i, j], phi_t[i, j], thr[i, j])
                        for j, f in enumerate(fdms)])
        for j, f in enumerate(fdms):
            for c, prop in enumerate(P.CMD):
                f[prop] = float(cmd[j, c])
            f.run()
        for dev, port in ports.items():
            for c, prop in enumerate(P.CMD):
                port.bus[prop] = torch.tensor(cmd[:, c], dtype=torch.float64, device=dev)
            port.step()
        if (i + 1) % 60 == 0:
            s = (i + 1) // 60 - 1
            rec['jsbsim'][s] = np.array([[f[p] for p in PROPS] for f in fdms])
            J = np.array([[f[p] for p in PW.STATE + PW.REC] for f in fdms])
            for dev, port in ports.items():
                rec[dev][s] = np.stack([port.thrust.cpu().numpy(), port.n2.cpu().numpy(),
                                        (port.fuel_flow / 3600.0).cpu().numpy(),
                                        port.tanks[:, 0].cpu().numpy(), port.tanks[:, 1].cpu().numpy()], -1)
                pos[dev][s] = PW.gap(PW.port_state(port), J)[:, 0]
            if len(ports) == 2:
                pos_cc[s] = PW.gap(PW.port_state(ports['cpu']), PW.port_state(ports['cuda']))[:, 0]
    lines = [f'fuel_out_check: {N} aircraft, {SECONDS:.0f} s, {FUEL:.0f} lb in each internal tank, throttle 0.6-0.9, '
             f'pilot on JSBSim, port open loop; devices {list(ports)}']
    out = {k: np.where((rec[k][:, :, 0] < 1.0).any(0), (rec[k][:, :, 0] < 1.0).argmax(0) + 1, -1) for k in rec}
    lines.append('second thrust first reads 0, per aircraft:')
    for k in rec:
        lines.append(f'  {k:7s}: {out[k].tolist()}')
    lines.append('per second, max over aircraft of |port - JSBSim|: thrust lb | N2 % | fuel flow lb/s | tank 0 lb | tank 1 lb'
                 ' | position ft (max / median)')
    for dev in ports:
        lines.append(f'  port-{dev}:')
        for s in range(T):
            if s % 5 and not (out['jsbsim'].min() - 3 <= s + 1 <= out['jsbsim'].max() + 3):
                continue
            d = np.abs(rec[dev][s] - rec['jsbsim'][s]).max(0)
            lines.append(f'    {s + 1:3d} s: ' + ' | '.join(f'{x:9.3g}' for x in d) +
                         f' | {pos[dev][s].max():9.3g} / {np.median(pos[dev][s]):9.3g}')
    if len(ports) == 2:
        lines.append('position gap port-cpu vs port-cuda (same code), max / median ft, every 10 s:')
        lines.append('  ' + '; '.join(f'{s + 1} s {pos_cc[s].max():.3g} / {np.median(pos_cc[s]):.3g}' for s in range(9, T, 10)))
        lines.append('per aircraft at the end, position gap ft: port-cpu vs JSBSim / port-cpu vs port-cuda')
        lines.append('  ' + ', '.join(f'{a:.2g}/{b:.2g}' for a, b in zip(pos['cpu'][-1], pos_cc[-1])))
    j = int(np.argmax(out['jsbsim']))
    lines.append(f'aircraft {j} (fuel out at {out["jsbsim"][j]} s): JSBSim thrust / N2 / fuel flow, then port-cpu')
    for s in range(max(0, out['jsbsim'][j] - 3), min(T, out['jsbsim'][j] + 5)):
        lines.append(f'    {s + 1:3d} s: ' + ' / '.join(f'{x:8.2f}' for x in rec['jsbsim'][s, j, :3]) + '   ' +
                     ' / '.join(f'{x:8.2f}' for x in rec['cpu'][s, j, :3]))
    text = '\n'.join(lines)
    print(text)
    open(OUT, 'w').write(text + '\n')
    print('saved', OUT)


if __name__ == '__main__':
    main()
