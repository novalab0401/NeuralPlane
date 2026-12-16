"""
What were the different actions of the policy-transfer branches (report 7.4-7.6)? Reads the saved rollouts only.

Actions: MultiDiscrete [41, 41, 41, 30] = aileron, elevator, rudder (index 0..40 -> -1..1, one step 0.05) and throttle
(0..29 -> 0.4..0.9, one step 0.0172). Per branched env, over the first episode (the done row excluded, see
t13_turn_split.py):
  - at the first different decision: which axes differ and by how many index steps
  - after it: share of decisions with any different action; per axis, share different and mean |index difference|
  - the same for the LAG-vs-LAG floor (1e-9) and NeuralPlane CPU vs GPU, for comparison
Writes results/t13_branch_actions.txt and results/t13_branch_actions.json (per-env rows, for a chart).

    python renders/lag_transfer/heading/t13_branch_actions.py
"""
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
RES = os.path.join(HERE, 'results')
AX = ('aileron', 'elevator', 'rudder', 'throttle')
STEP = (0.05, 0.05, 0.05, 0.5 / 29)
DT = 0.2


def load(names):
    parts = [np.load(os.path.join(RES, n)) for n in names]
    return {k: np.concatenate([p[k] for p in parts], 0) for k in ('state', 'done', 'action')}


def pair(a, b):
    N, T = a['done'].shape
    rows = []
    for i in range(N):
        da, db = np.where(a['done'][i])[0], np.where(b['done'][i])[0]
        end = min(da[0] if len(da) else T - 1, db[0] if len(db) else T - 1)
        A, B = a['action'][i, :end].astype(int), b['action'][i, :end].astype(int)
        diff = A != B
        if not diff.any():
            continue
        k = int(diff.any(-1).argmax())
        d0 = np.abs(A[k] - B[k])
        after = np.abs(A[k:] - B[k:])
        rows.append(dict(env=i, t=k * DT, axes=[AX[c] for c in range(4) if d0[c]], steps=[int(d0[c]) for c in range(4) if d0[c]],
                         n_after=len(after), share_any=float((after > 0).any(-1).mean()),
                         share_ax=[float((after[:, c] > 0).mean()) for c in range(4)],
                         mean_ax=[float(after[:, c].mean()) for c in range(4)],
                         # first 1 s (5 decisions) after the branch: how fast the difference spreads
                         share_any_1s=float((after[:5] > 0).any(-1).mean())))
    return N, rows


def report(name, N, rows, lines):
    lines.append(f'{name}: {len(rows)} of {N} envs branched')
    if not rows:
        return
    single = [r for r in rows if len(r['axes']) == 1]
    one_step = [r for r in rows if max(r['steps']) == 1]
    lines.append(f'  first different decision: one axis only in {len(single)} envs, a 1-step difference (next bin) in '
                 f'{len(one_step)} envs; largest step difference {max(max(r["steps"]) for r in rows)}')
    cnt = {a: sum(a in r['axes'] for r in rows) for a in AX}
    lines.append('  axes differing at the first different decision: ' + ', '.join(f'{a} {cnt[a]}' for a in AX))
    lines.append(f'  after the branch (to the episode end, median over envs {np.median([r["n_after"] for r in rows]) * DT:.0f} s): '
                 f'decisions with any different action {np.mean([r["share_any"] for r in rows]):.1%} '
                 f'(first 1 s: {np.mean([r["share_any_1s"] for r in rows]):.1%})')
    for c, a in enumerate(AX):
        sh = np.mean([r['share_ax'][c] for r in rows])
        md = np.mean([r['mean_ax'][c] for r in rows])
        lines.append(f'    {a:9s}: different in {sh:6.1%} of decisions, mean |difference| {md:.2f} steps '
                     f'= {md * STEP[c]:.3f} of the command range unit')


def main():
    t13 = lambda p: [f't13/{p}_{k}.npz' for k in range(8)]
    sup = lambda p: [f't13_supp/{p}_{k}.npz' for k in range(8)]
    L1, F1 = load(t13('lag')), load(t13('floor'))
    sets = [('seeds 1000-1199, LAG vs NeuralPlane GPU', L1, load(['t13/np_gpu.npz'])),
            ('seeds 1000-1199, LAG vs LAG perturbed 1e-9 (floor)', L1, F1),
            ('seeds 1000-1199, NeuralPlane CPU vs GPU', load(['t13_supp/np_cpu_s1000.npz']), load(['t13/np_gpu.npz'])),
            ('seeds 2000-2199, LAG vs NeuralPlane GPU', load(sup('lag_s2000')), load(['t13_supp/np_gpu_s2000.npz'])),
            ('seeds 2000-2199, LAG vs LAG perturbed 1e-9 (floor)', load(sup('lag_s2000')), load(sup('floor_s2000')))]
    lines = ['Behaviour branches: what the different actions were (first episode per env, 0.2 s decisions)']
    out = {}
    for name, a, b in sets:
        N, rows = pair(a, b)
        report(name, N, rows, lines)
        lines.append('')
        out[name] = rows
    text = '\n'.join(lines)
    print(text)
    open(os.path.join(RES, 't13_branch_actions.txt'), 'w').write(text + '\n')
    json.dump(out, open(os.path.join(RES, 't13_branch_actions.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
