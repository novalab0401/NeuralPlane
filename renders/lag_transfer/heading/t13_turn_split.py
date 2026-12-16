"""
Did any behaviour branch of the policy-transfer test (report 7.4-7.6, T1-3 and its supplement) turn the two aircraft
opposite ways, as the common-controller 180 deg reversal did in report 3.6 (condition 3, 7.89 km)?

Reads the saved rollouts (no new flights): LAG vs NeuralPlane GPU, LAG vs LAG perturbed 1e-9 (floor), NeuralPlane CPU vs
GPU, for seeds 1000-1199 and (where saved) 2000-2199. Per branched env, over the first episode (until either side ends):
  - first decision with a different action
  - after it: largest position gap (ft), largest heading gap (deg), largest target-heading gap (deg)
  - opposite turn: a stretch of >= 3 s while both have the same target heading (within 1 deg) in which the two headings
    move in opposite directions, each faster than 3 deg/s
Writes results/t13_turn_split.txt.

    python renders/lag_transfer/heading/t13_turn_split.py
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
RES = os.path.join(HERE, 'results')
R = 20925646.0
DT = 0.2


def load(names):
    parts = [np.load(os.path.join(RES, n)) for n in names]
    return {k: np.concatenate([p[k] for p in parts], 0) for k in ('state', 'done', 'action')}


def wrapdeg(x):
    return (x + 180.0) % 360.0 - 180.0


def runs_of(mask):
    """Length (decisions) of the longest run of True."""
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def pair(a, b):
    N, T = a['done'].shape
    rows = []
    for i in range(N):
        da, db = np.where(a['done'][i])[0], np.where(b['done'][i])[0]
        end = min(da[0] if len(da) else T - 1, db[0] if len(db) else T - 1)     # first episode only
        diff = (a['action'][i, :end] != b['action'][i, :end]).any(-1)
        if not diff.any():
            continue
        k = int(diff.argmax())
        sa, sb = a["state"][i, k:end], b["state"][i, k:end]   # the done row holds the next start on some sides
        pos = np.sqrt(((sa[:, 0] - sb[:, 0]) * R) ** 2 + ((sa[:, 1] - sb[:, 1]) * R * np.cos(sa[:, 0])) ** 2
                      + (sa[:, 2] - sb[:, 2]) ** 2)
        hd = np.abs(wrapdeg(np.degrees(sa[:, 5] - sb[:, 5])))
        td = np.abs(wrapdeg(sa[:, 12] - sb[:, 12]))                            # target heading is in degrees
        ra = wrapdeg(np.degrees(np.diff(sa[:, 5]))) / DT
        rb = wrapdeg(np.degrees(np.diff(sb[:, 5]))) / DT
        opp = (np.sign(ra) != np.sign(rb)) & (np.abs(ra) > 3) & (np.abs(rb) > 3) & (td[1:] < 1)
        rows.append(dict(env=i, first_s=k * DT, pos=pos.max(), hd=hd.max(), td=td.max(),
                         opp_s=runs_of(opp) * DT, end_pos=pos[-1], end_hd=hd[-1]))
    return N, rows


def report(name, N, rows, lines):
    lines.append(f'{name}: {len(rows)} of {N} envs branched')
    if not rows:
        return
    pos = np.array([r['pos'] for r in rows])
    hd = np.array([r['hd'] for r in rows])
    opp = [r for r in rows if r['opp_s'] >= 3.0]
    lines.append(f'  after the branch, largest position gap per env: median {np.median(pos):.3g} ft, '
                 f'90th pct {np.percentile(pos, 90):.3g} ft, max {pos.max():.3g} ft; '
                 f'envs over 1 km: {int((pos > 3280.84).sum())}')
    lines.append(f'  largest heading gap per env: median {np.median(hd):.3g} deg, max {hd.max():.3g} deg; '
                 f'envs over 30 / 90 deg: {int((hd > 30).sum())} / {int((hd > 90).sum())}')
    lines.append(f'  envs where the target heading differed after the branch (> 1 deg): '
                 f'{int(sum(r["td"] > 1 for r in rows))}')
    lines.append(f'  opposite turns (>= 3 s, same target, both > 3 deg/s, opposite ways): {len(opp)} envs')
    for r in sorted(rows, key=lambda r: -r['pos'])[:8]:
        lines.append(f'    env {r["env"]:3d}: branch {r["first_s"]:6.1f} s, max gap {r["pos"]:9.3g} ft, '
                     f'max heading gap {r["hd"]:6.1f} deg, longest opposite turn {r["opp_s"]:4.1f} s, '
                     f'at the end {r["end_pos"]:9.3g} ft / {r["end_hd"]:5.1f} deg')


def main():
    lines = ['Opposite-turn check of the behaviour branches (policy transfer, first episode per env, 0.2 s decisions)']
    t13 = lambda p: [f't13/{p}_{k}.npz' for k in range(8)]
    sup = lambda p: [f't13_supp/{p}_{k}.npz' for k in range(8)]
    L1, F1 = load(t13('lag')), load(t13('floor'))
    NPG1, NPC1 = load(['t13/np_gpu.npz']), load(['t13_supp/np_cpu_s1000.npz'])
    sets = [('seeds 1000-1199, LAG vs NeuralPlane GPU', L1, NPG1),
            ('seeds 1000-1199, LAG vs LAG perturbed 1e-9 (floor)', L1, F1),
            ('seeds 1000-1199, NeuralPlane CPU vs GPU', NPC1, NPG1)]
    if all(os.path.exists(os.path.join(RES, f)) for f in sup('lag_s2000') + sup('floor_s2000')):
        L2, F2 = load(sup('lag_s2000')), load(sup('floor_s2000'))
        NPG2 = load(['t13_supp/np_gpu_s2000.npz'])
        sets += [('seeds 2000-2199, LAG vs NeuralPlane GPU', L2, NPG2),
                 ('seeds 2000-2199, LAG vs LAG perturbed 1e-9 (floor)', L2, F2)]
    for name, a, b in sets:
        N, rows = pair(a, b)
        report(name, N, rows, lines)
        lines.append('')
    text = '\n'.join(lines)
    print(text)
    open(os.path.join(RES, 't13_turn_split.txt'), 'w').write(text + '\n')


if __name__ == '__main__':
    main()
