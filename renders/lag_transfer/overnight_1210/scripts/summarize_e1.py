"""
Re-write the E1 summary (.txt) from a saved parity_wide .pt, for runs whose summary step failed (the 300 s runs of
2026-12-09: every aircraft had left the range at some checkpoint and an empty max() raised). Same numbers as
parity_wide.py; the .pt is only read. Output: <pt name>_summary_1210.txt next to the .pt (no existing file touched).
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'robust', 'scripts')))
import parity_wide as PW  # noqa: E402

for path in sys.argv[1:]:
    d = torch.load(path, weights_only=False)
    rec, valid, seconds = d['rec'], d['valid'], d['seconds']
    J = rec['jsbsim']
    devs = [k for k in rec if k != 'jsbsim']
    out_t = valid.sum(0)
    lines = [f'E1 parity_wide (summary re-made 2026-12-10 from {os.path.basename(path)}): {J.shape[1]} aircraft, {seconds:.0f} s, '
             f'seed {d["seed"]}; {int((out_t < len(J)).sum())} aircraft left the range before the end; '
             f'aircraft in range at 60/120/180/240/300 s: ' +
             ' / '.join(str(int(valid[s - 1].sum())) if s <= len(J) else '-' for s in (60, 120, 180, 240, 300))]
    lines.append('worst / 90th percentile over aircraft still in range: position ft | heading deg | pitch deg | roll deg | u ft/s')
    pairs = [(x, 'jsbsim') for x in devs] + ([('cpu', 'cuda')] if 'cuda' in devs else [])
    for x, y in pairs:
        lines.append(f'  port-{x} vs {y if y == "jsbsim" else "port-" + y}:')
        for s in sorted({1, 5, 10, 20, 30, 45, 60, 90, 120, 180, 240, 300, int(seconds)}):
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
    out = os.path.splitext(path)[0] + '_summary_1210.txt'
    open(out, 'w').write(text + '\n')
    print('saved', out)
