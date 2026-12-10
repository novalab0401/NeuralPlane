"""
T1-3 analysis: a policy trained in NeuralPlane, run unchanged in LAG (lag_side.py mode=policy) and in NeuralPlane
(np_side.py mode=policy), against the LAG-vs-LAG floor (lag_side.py mode=policy perturb=1e-9).

    python renders/lag_transfer/heading/t13_analyze.py lag=<a.npz,b.npz,...> np=<np.npz> floor=<a.npz,b.npz,...> out=<prefix>

lag= and floor= take the LAG runs in env order (lag_side.py runs split over processes with seed offsets); they are
joined along the env axis. Writes <prefix>.txt (report) and <prefix>_rows.json (rows for charts).

Per pair (LAG vs NeuralPlane, LAG vs LAG floor):
  - branching: the first decision at which the two chose a different action, per env (none = identical all the way)
  - trajectory: position difference (ft) per decision, max / median over envs; at episode ends
Per side: episode statistics over complete episodes (return, length, end by timeout, targets reached, mean action
indices), with bootstrap 95% intervals of the difference of means against LAG.
"""
import json
import sys
import numpy as np

opts = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
R = 20925646.0
MAX_STEPS = 1000


def load(spec):
    parts = [np.load(p) for p in spec.split(',')]
    out = {k: np.concatenate([p[k] for p in parts], 0) for k in ('obs', 'state', 'reward', 'done', 'action')}
    out['keys'] = list(parts[0]['keys'])
    return out


L, NP, FL = load(opts['lag']), load(opts['np']), load(opts['floor'])
N, T = L['done'].shape
lines = [f'T1-3: {N} envs x {T - 1} decisions; LAG = {opts["lag"]}; NeuralPlane = {opts["np"]}; floor = {opts["floor"]}']


def pos_diff(a, b):
    sa, sb = a['state'], b['state']
    return np.sqrt(((sa[..., 0] - sb[..., 0]) * R) ** 2 + ((sa[..., 1] - sb[..., 1]) * R * np.cos(sa[..., 0])) ** 2
                   + (sa[..., 2] - sb[..., 2]) ** 2)


def episodes(x):
    """complete episodes per env: (env, start decision, end decision) with end = the decision whose step ended it"""
    eps = []
    for i in range(N):
        ends = np.flatnonzero(x['done'][i])
        start = 0
        for e in ends:
            eps.append((i, start, int(e)))
            start = int(e)
    return eps


def ep_stats(x):
    rows = []
    for i, s, e in episodes(x):
        th = x['state'][i, s + 1:e, 12]                       # target heading during the episode (before restart)
        reached = int((np.abs(np.diff(th)) > 1e-9).sum()) if len(th) > 1 else 0
        act = x['action'][i, s + 1:e + 1]
        rows.append(dict(env=i, start=s, length=e - s, ret=float(x['reward'][i, s + 1:e + 1].sum()),
                         timeout=int(e - s >= MAX_STEPS), reached=reached,
                         ail=float(act[:, 0].mean()), ele=float(act[:, 1].mean()), rud=float(act[:, 2].mean()),
                         thr=float(act[:, 3].mean()),
                         act_change=float((np.diff(act, axis=0) != 0).any(-1).mean()) if len(act) > 1 else 0.0))
    return rows


def boot_diff(a, b, n=2000, seed=0):
    g = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = [g.choice(a, len(a)).mean() - g.choice(b, len(b)).mean() for _ in range(n)]
    return a.mean() - b.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


rows_json = {'traj': [], 'branch': [], 'stats': []}
for name, B in (('LAG vs NeuralPlane', NP), ('LAG vs LAG floor', FL)):
    diff_act = (L['action'] != B['action']).any(-1)            # (N, T+1)
    first = np.where(diff_act.any(1), diff_act.argmax(1), -1)
    same_done = (L['done'] == B['done']).all(1)
    pos = pos_diff(L, B)
    ok = ~L['done'] & ~B['done']
    posm = np.where(ok, pos, np.nan)
    lines.append(f'\n== {name}')
    lines.append(f'envs with identical actions at every decision: {int((first < 0).sum())} of {N}; '
                 f'episode ends at the same decisions: {int(same_done.sum())} of {N}')
    if (first >= 0).any():
        lines.append(f'  first different action (decision) per branched env: {sorted(first[first >= 0].tolist())}')
    for t in [1, 50, 100, 250, 500, 750, 1000]:
        if t < T:
            col = posm[:, t]
            lines.append(f'  decision {t:5d} ({t * 0.2:5.0f} s): position ft max {np.nanmax(col):.3g}, '
                         f'median {np.nanmedian(col):.3g}, envs above 1 m: {int((col > 3.28).sum())}')
    nb = ~(first >= 0)
    if nb.any():
        lines.append(f'  non-branched envs only: largest position difference {np.nanmax(posm[nb]):.3g} ft')
    for t in range(25, T, 25):                                  # every 5 s: max over envs, for the chart
        rows_json['traj'].append(dict(t=round(t * 0.2), pair=name, max_ft=float(np.nanmax(posm[:, t - 24:t + 1])),
                                      med_ft=float(np.nanmedian(posm[:, t]))))
    rows_json['branch'].append(dict(pair=name, branched=int((first >= 0).sum()), n=N))

SL, SN, SF = ep_stats(L), ep_stats(NP), ep_stats(FL)
lines.append(f'\n== episode statistics (complete episodes: LAG {len(SL)}, NeuralPlane {len(SN)}, floor {len(SF)})')
lines.append('  measure        |   LAG mean |    NP mean | floor mean | NP - LAG [95% CI]              | floor - LAG [95% CI]')
for k in ('ret', 'length', 'timeout', 'reached', 'ail', 'ele', 'rud', 'thr', 'act_change'):
    a, b, f = [r[k] for r in SL], [r[k] for r in SN], [r[k] for r in SF]
    d1, lo1, hi1 = boot_diff(b, a)
    d2, lo2, hi2 = boot_diff(f, a, seed=1)
    lines.append(f'  {k:14s} | {np.mean(a):10.4g} | {np.mean(b):10.4g} | {np.mean(f):10.4g} | '
                 f'{d1:+.3g} [{lo1:+.3g}, {hi1:+.3g}] | {d2:+.3g} [{lo2:+.3g}, {hi2:+.3g}]')
    rows_json['stats'].append(dict(measure=k, lag=float(np.mean(a)), np=float(np.mean(b)), floor=float(np.mean(f)),
                                   np_minus_lag=float(d1), np_lo=float(lo1), np_hi=float(hi1),
                                   floor_minus_lag=float(d2), floor_lo=float(lo2), floor_hi=float(hi2)))
# per-episode pairing: the same env's first episode on both sides
pair = [(a, b) for a in SL for b in SN if a['env'] == b['env'] and a['start'] == 0 and b['start'] == 0]
if pair:
    lines.append(f'  first episodes paired by env: same length {sum(a["length"] == b["length"] for a, b in pair)} of '
                 f'{len(pair)}, same targets reached {sum(a["reached"] == b["reached"] for a, b in pair)} of {len(pair)}, '
                 f'largest return difference {max(abs(a["ret"] - b["ret"]) for a, b in pair):.3g}')
text = '\n'.join(lines)
print(text)
open(opts['out'] + '.txt', 'w').write(text + '\n')
json.dump(rows_json, open(opts['out'] + '_rows.json', 'w'))
print('saved', opts['out'] + '.txt', opts['out'] + '_rows.json')
