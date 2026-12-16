"""
Second look at parity_long_closed (WORKLOG section 26): JSBSim's engine stops when the fuel runs out, the lag_f16 port's
does not (no fuel starvation). This splits the task numbers at the first fuel-out: per aircraft over 10 s .. (first
second any of the four simulators reports thrust < 100 lb with the tanks empty, or the end), and reports fuel-out
times, thrust after fuel-out, and paired differences against jsbsim with 90% bootstrap intervals.

    python analyze_parity_long_closed.py [pt=<results/parity_long_closed_...pt>]
"""
import os
import sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.realpath(__file__))
opts = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
PT = opts.get('pt', os.path.join(HERE, '..', 'results', 'parity_long_closed_64x600s_seed0_fbw0.pt'))
NS = 12                                         # STATE columns; then alpha, mach, nz, thrust, weight
EMPTY_W = None


def boot(d, g, n=10000):
    d = d[np.isfinite(d)]
    m = d[g.integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), np.percentile(m, 5), np.percentile(m, 95)


def main():
    d = torch.load(PT, weights_only=False)
    rec, tgt = d['rec'], d['targets']
    names = list(rec)
    T, N = rec['jsbsim'].shape[:2]
    w_min = min(rec[k][:, :, NS + 4].min() for k in names)
    empty = {k: np.isclose(rec[k][:, :, NS + 4], w_min, atol=0.5) for k in names}          # tanks empty
    lines = [f'parity_long_closed second look: {PT}', f'lowest weight (tanks empty) {w_min:.1f} lb']
    fuel_out = {}
    for k in names:
        e = empty[k]
        fuel_out[k] = np.where(e.any(0), e.argmax(0), T)
        th = rec[k][:, :, NS + 3][e]
        lines.append(f'  {k:12s}: aircraft out of fuel by 600 s {int((fuel_out[k] < T).sum())}/{N}, first at '
                     f'{fuel_out[k].min() + 1} s, median {np.median(fuel_out[k][fuel_out[k] < T]) + 1:.0f} s; thrust while '
                     f'empty median {np.median(th) if th.size else float("nan"):.0f} lb, max {th.max() if th.size else float("nan"):.0f} lb')
    cut = np.minimum.reduce([fuel_out[k] for k in names])                                # per aircraft
    lines.append(f'window per aircraft: 10 s .. first fuel-out in any simulator (median {np.median(cut) + 1:.0f} s, '
                 f'shortest {cut.min() + 1} s)')
    task = {}
    for k in names:
        alive = (np.arange(T)[:, None] < cut[None, :]) & (np.arange(T)[:, None] >= 10)
        he = np.abs(rec[k][:, :, 2] - tgt['h'])
        be = np.abs(np.degrees(np.angle(np.exp(1j * (rec[k][:, :, 3] - np.radians(tgt['phi']))))))
        mach = rec[k][:, :, NS + 1]
        f = lambda a: np.array([a[alive[:, j], j].mean() for j in range(N)])
        task[k] = dict(alt=f(he), bank=f(be), within=f((he < 1000).astype(float)), mach=f(mach))
        lines.append(f'  {k:12s}: |alt err| {task[k]["alt"].mean():8.1f} ft | |bank err| {task[k]["bank"].mean():5.2f} deg | '
                     f'within 1,000 ft {task[k]["within"].mean():.4f} | Mach {task[k]["mach"].mean():.4f}')
    g = np.random.default_rng(0)
    lines.append('paired difference against jsbsim before fuel-out, mean [90% bootstrap interval]:')
    for k in names[1:]:
        parts = []
        for key, fmt in (('alt', '{:+.2f} ft'), ('bank', '{:+.3f} deg'), ('within', '{:+.4f}'), ('mach', '{:+.5f}')):
            m, lo, hi = boot(task[k][key] - task['jsbsim'][key], g)
            parts.append(f'{key} ' + fmt.format(m) + ' [' + fmt.format(lo) + ', ' + fmt.format(hi) + ']')
        lines.append(f'  {k:12s}: ' + '; '.join(parts))
    text = '\n'.join(lines)
    print(text)
    open(os.path.splitext(PT)[0] + '_analysis.txt', 'w').write(text + '\n')


if __name__ == '__main__':
    main()
