"""Where and how the long parity run (parity_long.py) drifts apart, aircraft by aircraft.

For each aircraft: the position gap per second for port-CPU vs JSBSim, port-GPU vs JSBSim and port-CPU vs port-GPU;
the first second each passes 1e-3 ft and 1 ft; the flight condition (JSBSim) just before. If port-CPU vs port-GPU
(same code, different rounding) drifts at the same time as port vs JSBSim, the drift is rounding-level differences
amplified by open-loop flight, not a modelling difference.
usage: analyze_parity_long.py <.pt> [--plot out.png]
"""
import sys
import numpy as np
import torch
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'robust', 'scripts'))
_argv, sys.argv = sys.argv, sys.argv[:1]
import parity_wide as PW  # noqa: E402
sys.argv = _argv

d = torch.load(sys.argv[1], weights_only=False)
rec, valid = d['rec'], d['valid']
J, C, G = rec['jsbsim'], rec['cpu'], rec['cuda']
T, N = J.shape[:2]
ns = len(PW.STATE)
gaps = {name: np.stack([PW.gap(a[t], b[t])[:, 0] for t in range(T)]) for name, (a, b) in
        {'cpu-jsb': (C, J), 'gpu-jsb': (G, J), 'cpu-gpu': (C, G)}.items()}
first = lambda g, thr: np.where((g > thr).any(0), (g > thr).argmax(0) + 1, -1)
lines = [f'{sys.argv[1]}: {N} aircraft, {T} s', 'aircraft | first s > 1e-3 ft (cpu-jsb, gpu-jsb, cpu-gpu) | first s > 1 ft (same) | '
         'final gap ft (same) | JSBSim at (first >1e-3 ft) - 1 s: alt kft, Mach, AoA deg, nz, bank deg | in range to s']
order = np.argsort([first(gaps['gpu-jsb'], 1e-3)[j] if first(gaps['gpu-jsb'], 1e-3)[j] > 0 else 10**9 for j in range(N)])
for j in order:
    f3 = [first(gaps[k], 1e-3)[j] for k in gaps]
    f1 = [first(gaps[k], 1.0)[j] for k in gaps]
    fin = [gaps[k][-1, j] for k in gaps]
    t = max(f3[1] - 2, 0) if f3[1] > 0 else T - 1
    cond = (J[t, j, 2] / 1e3, J[t, j, ns + 1], np.degrees(J[t, j, ns]), -J[t, j, ns + 2], np.degrees(J[t, j, 3]))
    lines.append(f'{j:3d} | {f3} | {f1} | ' + ', '.join(f'{x:.3g}' for x in fin) +
                 ' | ' + ', '.join(f'{x:.1f}' for x in cond) + f' | {valid[:, j].sum()}')
n3 = {k: int((first(gaps[k], 1e-3) > 0).sum()) for k in gaps}
lines.append(f'aircraft that ever pass 1e-3 ft: {n3}')
for s in sorted({s for s in (60, 120, 180, 300, 420) if s <= T} | {T}):
    m = valid[s - 1]
    lines.append(f'{s:4d} s: median gap ft  ' + ', '.join(f'{k} {np.median(gaps[k][s - 1, m]):.3g}' for k in gaps) +
                 f'  ({m.sum()} in range)')
text = '\n'.join(lines)
print(text)
open(os.path.splitext(sys.argv[1])[0] + '_analysis.txt', 'w').write(text + '\n')

if '--plot' in sys.argv:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    t = np.arange(1, T + 1)
    for ax, k in zip(axs, gaps):
        for j in range(N):
            g = np.where(valid[:, j], gaps[k][:, j], np.nan)
            ax.semilogy(t, np.maximum(g, 1e-10), lw=0.7, alpha=0.6)
        ax.set_title(k + ' position gap (ft)')
        ax.set_xlabel('time (s)')
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(sys.argv[sys.argv.index('--plot') + 1], dpi=110)
