"""
Long E1 (overnight 2026-12-10, WORKLOG.md section 5): does the lag_f16 port stay on LAG's JSBSim F-16 for 10 minutes
of manoeuvring flight through the F-16's own flight-control laws (fbw-override 0, as LAG's tasks fly)?

parity_wide.py's random full-range commands crash most aircraft within two minutes, so its late samples are few. Here
every aircraft is flown by a simple pilot: random target altitudes (10-35 kft, new every 20-60 s), random bank angles
(+-75 deg, new every 4-15 s) and random throttle (0.3-0.9, new every 10-30 s). The pilot looks at JSBSim's state only;
the port (CPU and GPU) gets the very same command sequence, open loop. So the port is tested exactly as in a transfer:
does it fly what JSBSim flies, given the same inputs, for a long time.

    python parity_long.py [aircraft=64] [seconds=600] [seed=0] [out=<.pt>]
"""
import os
import sys
import time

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
sys.argv = _argv
P = PW.P
PW.FBW_OVERRIDE = 0.0
N, SECONDS, SEED = int(opts.get('aircraft', 64)), float(opts.get('seconds', 600)), int(opts.get('seed', 0))
OUT = opts.get('out', os.path.join(HERE, '..', 'results', f'parity_long_{N}x{SECONDS:.0f}s_seed{SEED}_fbw0.pt'))


def schedule(steps, k, g, lo, hi, tmin, tmax):
    """Piecewise-constant random targets."""
    out = np.zeros((steps, k))
    for j in range(k):
        t = 0
        while t < steps:
            d = int(g.uniform(tmin, tmax) * 60)
            out[t:t + d, j] = g.uniform(lo, hi)
            t += d
    return out


def pilot(f, h_t, phi_t, thr):
    """Stick commands from JSBSim's state: pitch toward a climb angle that closes the altitude error, bank toward
    the target bank, with a little extra pull in a bank. Elevator stick: negative = pull."""
    h, th, ph = f['position/h-sl-ft'], f['attitude/theta-rad'], f['attitude/phi-rad']
    q, p = f['velocities/q-rad_sec'], f['velocities/p-rad_sec']
    th_d = np.clip((h_t - h) * 4e-4, -0.25, 0.25)
    pull = 0.4 * (1.0 / max(np.cos(ph), 0.3) - 1.0)
    el = np.clip(-(3.0 * (th_d - th) - 1.0 * q) - pull, -1.0, 1.0)
    ail = np.clip(2.0 * (np.radians(phi_t) - ph) - 0.3 * p, -1.0, 1.0)
    return el, ail, 0.0, thr


def main():
    g = np.random.default_rng(2000 + SEED)
    starts = np.stack([g.uniform(12000, 32000, N), g.uniform(500, 850, N), g.uniform(0, 360, N)], -1)
    steps = round(SECONDS * 60)
    h_t = schedule(steps, N, g, 10000, 35000, 20, 60)
    phi_t = schedule(steps, N, g, -75, 75, 4, 15)
    thr = schedule(steps, N, g, 0.3, 0.9, 10, 30)
    fdms = [P.jsb(*s) for s in starts]
    for f in fdms:
        f['fcs/fbw-override'] = 0.0
    ports = {dev: PW.make_port(dev, fdms) for dev in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu'])}
    rec = {name: [] for name in ['jsbsim'] + list(ports)}
    cmd_log = np.zeros((steps, N, 4), dtype=np.float32)
    t0 = time.time()
    for i in range(steps):
        cmd = np.array([pilot(f, h_t[i, j], phi_t[i, j], thr[i, j]) for j, f in enumerate(fdms)])
        cmd_log[i] = cmd
        for j, f in enumerate(fdms):
            for c, name in enumerate(P.CMD):
                f[name] = float(cmd[j, c])
            f.run()
        for dev, port in ports.items():
            for c, name in enumerate(P.CMD):
                port.bus[name] = torch.tensor(cmd[:, c], dtype=torch.float64, device=dev)
            port.step()
        if (i + 1) % 60 == 0:
            rec['jsbsim'].append(np.array([[f[p] for p in PW.STATE + PW.REC] for f in fdms]))
            for dev, port in ports.items():
                rec[dev].append(PW.port_state(port))
            if (i + 1) % 3600 == 0:
                J = np.stack(rec['jsbsim'])
                ok = (J[-1, :, 2] >= 1000).sum()
                gp = PW.gap(rec['cuda' if 'cuda' in ports else 'cpu'][-1], rec['jsbsim'][-1])[:, 0]
                print(f'{(i + 1) / 60:.0f} s ({time.time() - t0:.0f} s wall): {ok} aircraft above 1,000 ft; '
                      f'port vs JSBSim position gap now max {gp.max():.3g} ft', flush=True)
    rec = {k: np.stack(v) for k, v in rec.items()}
    J = rec['jsbsim']
    bad = (J[:, :, 2] < 1000) | ~np.isfinite(J).all(-1)
    out_t = np.where(bad.any(0), bad.argmax(0), len(J))
    valid = np.arange(len(J))[:, None] < out_t[None, :]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    torch.save(dict(rec=rec, starts=starts, valid=valid, seconds=SECONDS, seed=SEED, cmd=cmd_log,
                    targets=dict(h=h_t[::60], phi=phi_t[::60], thr=thr[::60])), OUT)

    lines = [f'parity_long: {N} aircraft, {SECONDS:.0f} s, seed {SEED}, fbw-override 0 (F-16 flight-control laws), '
             f'pilot flies JSBSim, port gets the same commands open loop; devices {list(ports)}; '
             f'{int((out_t < len(J)).sum())} aircraft left the range (below 1,000 ft or NaN in JSBSim) before the end']
    a_deg = np.degrees(J[:, :, len(PW.STATE)])[valid]
    mach, nz, alt = J[:, :, len(PW.STATE) + 1][valid], J[:, :, len(PW.STATE) + 2][valid], J[:, :, 2][valid]
    phi = np.degrees(J[:, :, 3])[valid]
    lines.append('envelope flown (JSBSim, 1 s samples, 1st / 50th / 99th percentile): '
                 f'AoA deg {np.percentile(a_deg, 1):.1f} / {np.median(a_deg):.1f} / {np.percentile(a_deg, 99):.1f}; '
                 f'Mach {np.percentile(mach, 1):.2f} / {np.median(mach):.2f} / {np.percentile(mach, 99):.2f}; '
                 f'n-pilot-z g {np.percentile(nz, 1):.1f} / {np.median(nz):.1f} / {np.percentile(nz, 99):.1f}; '
                 f'|bank| deg 99th {np.percentile(np.abs(phi), 99):.0f}; '
                 f'altitude kft {np.percentile(alt, 1) / 1e3:.1f} / {np.median(alt) / 1e3:.1f} / {np.percentile(alt, 99) / 1e3:.1f}')
    lines.append('worst / 90th percentile over aircraft still in range: position ft | heading deg | pitch deg | roll deg | u ft/s')
    pairs = [(d, 'jsbsim') for d in ports] + ([('cpu', 'cuda')] if 'cuda' in ports else [])
    for x, y in pairs:
        lines.append(f'  port-{x} vs {y if y == "jsbsim" else "port-" + y}:')
        for s in sorted({1, 10, 30, 60, 120, 180, 240, 300, 420, 540, int(SECONDS)}):
            if s > len(J):
                continue
            m = valid[s - 1]
            if not m.any():
                lines.append(f'    {s:4d} s (  0 aircraft): -')
                continue
            gp = PW.gap(rec[x][s - 1][m], rec[y][s - 1][m])
            lines.append(f'    {s:4d} s ({m.sum():3d} aircraft): ' + ' | '.join(
                f'{gp[:, c].max():9.3g} / {np.percentile(gp[:, c], 90):9.3g}' for c in range(5)))
    text = '\n'.join(lines)
    print(text)
    open(os.path.splitext(OUT)[0] + '.txt', 'w').write(text + '\n')
    print('saved', OUT)


if __name__ == '__main__':
    main()
