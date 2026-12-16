"""
Closed-loop counterpart of parity_long.py (report section 6.5, 2026-12-15).

parity_long.py: one pilot looks at JSBSim's state, and lag_f16 (CPU, GPU) replays the same commands open loop. Once the
states part, the port gets commands made for another aircraft and nothing pulls it back (it left the range and went to
NaN from 202 s on).

Here every simulator has its own copy of the same pilot, which looks at its own aircraft's state. Same seed, same 64
starts, same target schedules (altitude 10-35 kft, bank +-75 deg, throttle 0.3-0.9) as parity_long.py seed 0, so the
JSBSim run here is the open-loop run's JSBSim flight (checked at the end). Four simulators:
    jsbsim       LAG's JSBSim F-16 (fbw-override 0, the F-16 flight-control laws)
    jsbsim_pert  the same, but after every 0.2 s the wind (north, east, down) is set to +-1e-9 ft/s, random signs
                 (as heading/lag_side.py perturb=1e-9): the same-model reference for how far two runs part by themselves
    cpu, cuda    lag_f16 on the CPU and on the GPU
Reported: position gaps over time for jsbsim vs cpu / cuda / jsbsim_pert and cpu vs cuda, and the task (tracking
error of target altitude and bank, aircraft lost) of each simulator, with paired per-aircraft differences against
jsbsim and their 90% bootstrap intervals.

    python parity_long_closed.py [aircraft=64] [seconds=600] [seed=0] [perturb=1e-9] [fuel=3486,3486] [out=<.pt>]
fuel: starting fuel per tank (lb) on all four simulators (default: f16.xml, 1,500 + 1,500 lb, as LAG).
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
FUEL = [float(x) for x in opts['fuel'].split(',')] if 'fuel' in opts else None
P.FUEL = FUEL                                       # P.jsb and PW.make_port read it
N, SECONDS, SEED = int(opts.get('aircraft', 64)), float(opts.get('seconds', 600)), int(opts.get('seed', 0))
EPS = float(opts.get('perturb', 1e-9))
_FTAG = '' if FUEL is None else '_fuel' + '-'.join(f'{x:g}' for x in FUEL)
OUT = opts.get('out', os.path.join(HERE, '..', 'results', f'parity_long_closed_{N}x{SECONDS:.0f}s_seed{SEED}_fbw0{_FTAG}.pt'))
OPEN = os.path.join(HERE, '..', 'results', f'parity_long_{N}x{SECONDS:.0f}s_seed{SEED}_fbw0.pt')
WIND = ('atmosphere/wind-north-fps', 'atmosphere/wind-east-fps', 'atmosphere/wind-down-fps')
PILOT_IN = ('position/h-sl-ft', 'attitude/theta-rad', 'attitude/phi-rad', 'velocities/q-rad_sec', 'velocities/p-rad_sec')


def schedule(steps, k, g, lo, hi, tmin, tmax):
    """Piecewise-constant random targets (as parity_long.py, same random draws)."""
    out = np.zeros((steps, k))
    for j in range(k):
        t = 0
        while t < steps:
            d = int(g.uniform(tmin, tmax) * 60)
            out[t:t + d, j] = g.uniform(lo, hi)
            t += d
    return out


def pilot(h, th, ph, q, p, h_t, phi_t, thr):
    """parity_long.py's pilot, word for word, on Python floats: every simulator runs this same scalar code."""
    th_d = np.clip((h_t - h) * 4e-4, -0.25, 0.25)
    pull = 0.4 * (1.0 / max(np.cos(ph), 0.3) - 1.0)
    el = np.clip(-(3.0 * (th_d - th) - 1.0 * q) - pull, -1.0, 1.0)
    ail = np.clip(2.0 * (np.radians(phi_t) - ph) - 0.3 * p, -1.0, 1.0)
    return el, ail, 0.0, thr


def port_pilot_in(port):
    phi, theta, _ = port.euler
    cols = [port.loc['alt'], theta, phi, port.pqr[:, 1], port.pqr[:, 0]]
    return torch.stack(cols, -1).detach().cpu().double().numpy().tolist()


def boot_ci(d, g, n=10000):
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan, np.nan, np.nan
    m = d[g.integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), np.percentile(m, 5), np.percentile(m, 95)


def main():
    g = np.random.default_rng(2000 + SEED)
    starts = np.stack([g.uniform(12000, 32000, N), g.uniform(500, 850, N), g.uniform(0, 360, N)], -1)
    steps = round(SECONDS * 60)
    h_t = schedule(steps, N, g, 10000, 35000, 20, 60)
    phi_t = schedule(steps, N, g, -75, 75, 4, 15)
    thr = schedule(steps, N, g, 0.3, 0.9, 10, 30)
    prng = np.random.default_rng(7000 + SEED)                       # perturbation signs only
    jsbs = {'jsbsim': [P.jsb(*s) for s in starts], 'jsbsim_pert': [P.jsb(*s) for s in starts]}
    for fl in jsbs.values():
        for f in fl:
            f['fcs/fbw-override'] = 0.0
    ports = {dev: PW.make_port(dev, jsbs['jsbsim']) for dev in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu'])}
    names = list(jsbs) + list(ports)
    rec = {k: [] for k in names}
    cmd_log = {k: np.zeros((steps, N, 4), dtype=np.float32) for k in names}
    t0 = time.time()
    for i in range(steps):
        if EPS > 0 and i % 12 == 0:                                   # every 0.2 s, before the step
            for f in jsbs['jsbsim_pert']:
                for w, sg in zip(WIND, prng.choice([-1.0, 1.0], size=3)):
                    f[w] = sg * EPS
        for name, fl in jsbs.items():
            cmd = np.array([pilot(*[f[p] for p in PILOT_IN], h_t[i, j], phi_t[i, j], thr[i, j])
                            for j, f in enumerate(fl)])
            cmd_log[name][i] = cmd
            for j, f in enumerate(fl):
                for c, prop in enumerate(P.CMD):
                    f[prop] = float(cmd[j, c])
                f.run()
        for dev, port in ports.items():
            st = port_pilot_in(port)
            cmd = np.array([pilot(*st[j], h_t[i, j], phi_t[i, j], thr[i, j]) for j in range(N)])
            cmd_log[dev][i] = cmd
            for c, prop in enumerate(P.CMD):
                port.bus[prop] = torch.tensor(cmd[:, c], dtype=torch.float64, device=dev)
            port.step()
        if (i + 1) % 60 == 0:
            for name, fl in jsbs.items():
                rec[name].append(np.array([[f[p] for p in PW.STATE + PW.REC] for f in fl]))
            for dev, port in ports.items():
                rec[dev].append(PW.port_state(port))
            if (i + 1) % 3600 == 0:
                msg = []
                for x in names[1:]:
                    gp = PW.gap(rec[x][-1], rec['jsbsim'][-1])[:, 0]
                    msg.append(f'{x} vs jsbsim median {np.nanmedian(gp):.3g} max {np.nanmax(gp):.3g} ft')
                print(f'{(i + 1) / 60:.0f} s ({time.time() - t0:.0f} s wall): ' + '; '.join(msg), flush=True)
    rec = {k: np.stack(v) for k, v in rec.items()}                    # (T, N, props)
    T = len(rec['jsbsim'])
    tgt = dict(h=h_t[59::60], phi=phi_t[59::60], thr=thr[59::60])     # target in force at each 1 s record
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    torch.save(dict(rec=rec, starts=starts, seconds=SECONDS, seed=SEED, perturb=EPS, targets=tgt,
                    cmd={k: v[::12] for k, v in cmd_log.items()}), OUT)   # commands every 0.2 s

    # aircraft lost per simulator: first second below 1,000 ft or non-finite
    lost = {}
    for k in names:
        bad = (rec[k][:, :, 2] < 1000) | ~np.isfinite(rec[k]).all(-1)
        lost[k] = np.where(bad.any(0), bad.argmax(0), T)
    lines = [f'parity_long_closed: {N} aircraft, {SECONDS:.0f} s, seed {SEED}, fbw-override 0, every simulator flown by '
             f'its own copy of the parity_long pilot (closed loop); jsbsim_pert = jsbsim with +-{EPS:g} ft/s wind '
             f'every 0.2 s; devices {list(ports)}']
    if FUEL is not None:
        lines.append(f'fuel per tank {FUEL} lb on all simulators (the open-loop run used f16.xml fuel; no identity check)')
    elif os.path.exists(OPEN):                                        # the JSBSim flight is the open-loop run's
        J0 = torch.load(OPEN, weights_only=False)['rec']['jsbsim']
        d = np.abs(J0 - rec['jsbsim']).max()
        lines.append(f'check: this run\'s jsbsim vs parity_long open-loop jsbsim, largest state difference {d:.3g} '
                     f'({"identical flight" if d == 0 else "NOT identical"})')
    lines.append('aircraft lost (below 1,000 ft or NaN) before the end: ' +
                 ', '.join(f'{k} {int((lost[k] < T).sum())}' for k in names))

    # position gap over time
    lines.append('')
    lines.append('position gap (ft) over aircraft flying in both: median / 90th percentile / max')
    pairs = [('cpu', 'jsbsim'), ('cuda', 'jsbsim'), ('cpu', 'cuda'), ('jsbsim_pert', 'jsbsim')]
    pairs = [p for p in pairs if p[0] in rec and p[1] in rec]
    secs = [s for s in (1, 30, 60, 90, 120, 150, 180, 240, 300, 360, 420, 480, 540, 600) if s <= T]
    gaps = {}
    for x, y in pairs:
        both = (np.arange(T)[:, None] < np.minimum(lost[x], lost[y])[None, :])
        gp = np.stack([PW.gap(rec[x][t], rec[y][t])[:, 0] for t in range(T)])
        gp[~both] = np.nan
        gaps[f'{x}-{y}'] = gp
        lines.append(f'  {x} vs {y}:')
        for s in secs:
            v = gp[s - 1][np.isfinite(gp[s - 1])]
            lines.append(f'    {s:4d} s ({len(v):2d} aircraft): {np.median(v):10.3g} / {np.percentile(v, 90):10.3g} / '
                         f'{v.max():10.3g}' if len(v) else f'    {s:4d} s ( 0 aircraft): -')
    for k, gp in gaps.items():
        first = np.array([np.argmax(gp[:, j] > 1.0) + 1 if (gp[:, j] > 1.0).any() else np.nan for j in range(N)])
        lines.append(f'  {k}: first second the gap passes 1 ft, median over aircraft {np.nanmedian(first):.0f} s '
                     f'({int(np.isfinite(first).sum())}/{N} aircraft pass it)')

    # task: tracking of the targets, per aircraft, over the whole flight (from 10 s, while flying)
    lines.append('')
    lines.append('task performance per simulator (per aircraft over 10 s..end while flying, then mean over aircraft):')
    lines.append('  mean |altitude - target| ft | mean |bank - target| deg | fraction of time within 1,000 ft of the '
                 'altitude target | mean Mach')
    task = {}
    for k in names:
        alive = np.arange(T)[:, None] < lost[k][None, :]
        alive[:10] = False
        he = np.abs(rec[k][:, :, 2] - tgt['h'])
        be = np.abs(np.degrees(np.angle(np.exp(1j * (rec[k][:, :, 3] - np.radians(tgt['phi']))))))
        mach = rec[k][:, :, len(PW.STATE) + 1]
        f = lambda a: np.array([a[alive[:, j], j].mean() if alive[:, j].any() else np.nan for j in range(N)])
        task[k] = dict(alt=f(he), bank=f(be), within=f((he < 1000).astype(float)), mach=f(mach))
        lines.append(f'  {k:12s}: {np.nanmean(task[k]["alt"]):8.1f} | {np.nanmean(task[k]["bank"]):6.2f} | '
                     f'{np.nanmean(task[k]["within"]):.4f} | {np.nanmean(task[k]["mach"]):.4f}')
    bg = np.random.default_rng(0)
    lines.append('paired difference against jsbsim, mean over aircraft [90% bootstrap interval]:')
    for k in names[1:]:
        parts = []
        for key, fmt in (('alt', '{:+.2f} ft'), ('bank', '{:+.3f} deg'), ('within', '{:+.4f}'), ('mach', '{:+.5f}')):
            m, lo, hi = boot_ci(task[k][key] - task['jsbsim'][key], bg)
            parts.append(f'{key} ' + fmt.format(m) + ' [' + fmt.format(lo) + ', ' + fmt.format(hi) + ']')
        lines.append(f'  {k:12s}: ' + '; '.join(parts))
    text = '\n'.join(lines)
    print(text)
    open(os.path.splitext(OUT)[0] + '.txt', 'w').write(text + '\n')
    print('saved', OUT)


if __name__ == '__main__':
    main()
