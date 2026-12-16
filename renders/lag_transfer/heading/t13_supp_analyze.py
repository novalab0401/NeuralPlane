"""
T1-3 supplementary analysis (2026-12-13), for the formal report. Reads results/t13 and results/t13_supp, writes
results/t13_supp/supp.txt and supp_rows.json. Nothing in results/t13 is changed.

    python renders/lag_transfer/heading/t13_supp_analyze.py

Parts
  A. perturbation sweep (seeds 1000-1199): LAG vs LAG with wind +-eps ft/s, eps = 1e-9 (the T1-3 floor) .. 1e-13
     -> envs that branched (some decision differs) and when; NeuralPlane GPU / CPU against the same LAG run
  B. same-code baseline: NeuralPlane CPU vs NeuralPlane GPU (seeds 1000-1199)
  C. independent repeat on new start conditions (seeds 2000-2199): LAG, LAG floor 1e-9, NeuralPlane GPU
  D. paired equivalence (TOST) on both seed sets: per env, totals over the 1000 decisions (return, targets reached,
     episodes completed) and means (action indices); the difference NeuralPlane - LAG per env, paired bootstrap
     90% interval; equivalent when the interval lies inside the margin fixed below (before looking at seeds 2000).
"""
import json
import os
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
T13, SUP = os.path.join(H, 'results/t13'), os.path.join(H, 'results/t13_supp')
DT = 0.2


def load(paths):
    parts = [np.load(p) for p in paths]
    return {k: np.concatenate([p[k] for p in parts], 0) for k in ('obs', 'state', 'reward', 'done', 'action')}


def lag8(folder, tag):
    return load([os.path.join(folder, f'{tag}_{k}.npz') for k in range(8)])


def branch(a, b):
    d = (a['action'] != b['action']).any(-1)
    return np.where(d.any(1), d.argmax(1), -1)            # first differing decision, -1 = never


def identical_curve(first, T):
    """fraction of envs whose actions are still identical up to decision t, every 5 s"""
    return [(round(t * DT), float(((first < 0) | (first > t)).mean())) for t in range(0, T, 25)]


def per_env(x):
    """per env over the whole run: total return, targets reached, completed episodes, mean action indices"""
    th = x['state'][..., 12]
    done = x['done'].astype(bool)
    sw = (np.abs(np.diff(th, axis=1)) > 1e-9) & ~done[:, 1:] & ~done[:, :-1]  # target switches, not restarts
    sw[:, 0] = False                                         # as t13_analyze: decisions inside episodes only
    reached = sw.sum(1)
    return dict(ret=x['reward'][:, 1:].sum(1), reached=reached.astype(float), episodes=done[:, 1:].sum(1).astype(float),
                ail=x['action'][:, 1:, 0].mean(1), ele=x['action'][:, 1:, 1].mean(1),
                rud=x['action'][:, 1:, 2].mean(1), thr=x['action'][:, 1:, 3].mean(1))


def paired_ci(d, level=0.90, n=5000, seed=0):
    g = np.random.default_rng(seed)
    m = np.array([g.choice(d, len(d)).mean() for _ in range(n)])
    a = (1 - level) / 2 * 100
    return float(d.mean()), float(np.percentile(m, a)), float(np.percentile(m, 100 - a))


lines, rows = [], {'sweep': [], 'curves': [], 'tost': [], 'repeat': []}
L1 = lag8(T13, 'lag')
NPG1 = load([os.path.join(T13, 'np_gpu.npz')])
NPC1 = load([os.path.join(SUP, 'np_cpu_s1000.npz')])
N, T = L1['done'].shape

# ---- A + B
lines.append(f'== A. perturbation sweep, seeds 1000-1199 ({N} envs x {T - 1} decisions); pairs against the same LAG run')
lines.append('  pair                         | branched envs | earliest | median first | identical @100 s | @150 s')
pairs = [('LAG vs LAG wind 1e-9 (floor)', lag8(T13, 'floor'))]
for e in ('1e-10', '1e-11', '1e-12', '1e-13'):
    pairs.append((f'LAG vs LAG wind {e}', lag8(SUP, f'sweep{e}_s1000')))
pairs += [('LAG vs NeuralPlane GPU', NPG1), ('LAG vs NeuralPlane CPU', NPC1)]
for name, B in pairs:
    f = branch(L1, B)
    br = f[f >= 0]
    idc = identical_curve(f, T)
    i100 = dict(idc)[100]
    i150 = dict(idc)[150]
    lines.append(f'  {name:28s} | {len(br):3d} of {N} | {br.min() * DT if len(br) else float("nan"):6.1f} s | '
                 f'{np.median(br) * DT if len(br) else float("nan"):8.1f} s | {i100:.3f} | {i150:.3f}')
    rows['sweep'].append(dict(pair=name, branched=int(len(br)), n=N, earliest_s=float(br.min() * DT) if len(br) else None,
                              median_s=float(np.median(br) * DT) if len(br) else None))
    rows['curves'] += [dict(pair=name, t=t, identical=v) for t, v in idc]
f = branch(NPG1, NPC1)
br = f[f >= 0]
lines.append(f'\n== B. same code, CPU vs GPU (NeuralPlane CPU vs NeuralPlane GPU, seeds 1000-1199): branched {len(br)} of {N}'
             + (f', first at {br.min() * DT:.1f} s, median {np.median(br) * DT:.1f} s' if len(br) else ''))
rows['curves'] += [dict(pair='NeuralPlane CPU vs GPU', t=t, identical=v) for t, v in identical_curve(f, T)]
rows['sweep'].append(dict(pair='NeuralPlane CPU vs GPU', branched=int(len(br)), n=N,
                          earliest_s=float(br.min() * DT) if len(br) else None,
                          median_s=float(np.median(br) * DT) if len(br) else None))
st = NPG1['state'] - NPC1['state']
lines.append(f'  largest state difference at decision 1: {np.abs(st[:, 1]).max():.3g}; at decision 50: {np.abs(st[:, 50]).max():.3g}')

# ---- C
L2, F2, NP2 = lag8(SUP, 'lag_s2000'), lag8(SUP, 'floor_s2000'), load([os.path.join(SUP, 'np_gpu_s2000.npz')])
lines.append(f'\n== C. independent repeat, seeds 2000-2199')
for name, B in (('LAG vs NeuralPlane GPU', NP2), ('LAG vs LAG floor 1e-9', F2)):
    f = branch(L2, B)
    br = f[f >= 0]
    same_done = int((L2['done'] == B['done']).all(1).sum())
    lines.append(f'  {name:24s}: branched {len(br)} of {N}' + (f', earliest {br.min() * DT:.1f} s, median {np.median(br) * DT:.1f} s'
                 if len(br) else '') + f'; episode ends at the same decisions {same_done} of {N}')
    rows['repeat'].append(dict(pair=name, branched=int(len(br)), n=N, same_done=same_done,
                               earliest_s=float(br.min() * DT) if len(br) else None,
                               median_s=float(np.median(br) * DT) if len(br) else None))
    rows['curves'] += [dict(pair=name + ' (seeds 2000)', t=t, identical=v) for t, v in identical_curve(f, T)]

# ---- D. TOST. Margins fixed here, written before the seed-2000 numbers were read:
#   return: 1 % of the LAG mean per-env total; targets reached: 0.1 per env (over ~6); episodes: 0.05 per env;
#   action indices: 0.1 index (the action grid steps are 1 index)
lines.append('\n== D. paired equivalence (TOST, 90% paired bootstrap interval of NeuralPlane - LAG per env)')
for seeds, Lx, Bx, Fx in (('1000-1199', L1, NPG1, lag8(T13, 'floor')), ('2000-2199', L2, NP2, F2)):
    a, b, fl = per_env(Lx), per_env(Bx), per_env(Fx)
    margins = dict(ret=0.01 * abs(a['ret'].mean()), reached=0.1, episodes=0.05, ail=0.1, ele=0.1, rud=0.1, thr=0.1)
    lines.append(f'  seeds {seeds}')
    lines.append('    measure  | LAG mean/env | NP - LAG [90% CI]          | margin  | equivalent | floor - LAG [90% CI]')
    for k, m in margins.items():
        d, lo, hi = paired_ci(b[k] - a[k])
        d2, lo2, hi2 = paired_ci(fl[k] - a[k], seed=1)
        eq = bool(-m < lo and hi < m)
        lines.append(f'    {k:8s} | {a[k].mean():12.4g} | {d:+.3g} [{lo:+.3g}, {hi:+.3g}] | +-{m:.3g} | {"yes" if eq else "NO"} | '
                     f'{d2:+.3g} [{lo2:+.3g}, {hi2:+.3g}]')
        rows['tost'].append(dict(seeds=seeds, measure=k, lag=float(a[k].mean()), diff=d, lo=lo, hi=hi, margin=float(m),
                                 equivalent=eq, floor_diff=d2, floor_lo=lo2, floor_hi=hi2))
text = '\n'.join(lines)
print(text)
open(os.path.join(SUP, 'supp.txt'), 'w').write(text + '\n')
json.dump(rows, open(os.path.join(SUP, 'supp_rows.json'), 'w'))
print('saved', os.path.join(SUP, 'supp.txt'))
