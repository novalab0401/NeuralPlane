"""
Compare a lag_side.py run with an np_side.py run (same mode, seed, n, steps): per decision, the largest difference of
the observation, the reward, where episodes ended, and the aircraft state (position in ft, angles in deg, speeds).

    python renders/lag_transfer/heading/compare.py <lag.npz> <np.npz> [out=<.txt>]
"""
import sys
import numpy as np

A, B = np.load(sys.argv[1]), np.load(sys.argv[2])
opts = dict(a.split('=', 1) for a in sys.argv[3:] if '=' in a)
keys = list(A['keys'])
N, T = A['done'].shape
R = 20925646.0
lines = [f'{sys.argv[1]} vs {sys.argv[2]}: {N} envs x {T - 1} decisions']
same_done = (A['done'] == B['done']).all(1)
lines.append(f'episode ends at the same decisions: {int(same_done.sum())} of {N} envs; episodes ended (LAG): '
             f'{A["done"].sum(1).astype(int).tolist()}, (NeuralPlane): {B["done"].sum(1).astype(int).tolist()}')
lines.append(f'same actions: {bool((A["action"] == B["action"]).all())}'
             + ('' if (A['action'] == B['action']).all() else
                f' (first difference at decision {int(np.argmax((A["action"] != B["action"]).any(-1).any(0)))})'))
d_obs = np.abs(A['obs'] - B['obs'])
d_rew = np.abs(A['reward'] - B['reward'])
sa, sb = A['state'], B['state']
pos = np.sqrt(((sa[..., 0] - sb[..., 0]) * R) ** 2 + ((sa[..., 1] - sb[..., 1]) * R * np.cos(sa[..., 0])) ** 2
              + (sa[..., 2] - sb[..., 2]) ** 2)
ang = np.degrees(np.abs(np.angle(np.exp(1j * (sa[..., 3:6] - sb[..., 3:6]))))).max(-1)
ok = ~A['done'] & ~B['done']                      # state after a restart is recorded differently on the two sides
lines.append('decision | max |obs diff| | max |reward diff| | position ft (max) | angle deg (max) | target heading deg | sim time s')
for t in [0, 1, 2, 5, 10, 50, 100, 150, 300, 500, 750, 1000, 1250, 1500]:
    if t >= T:
        continue
    m = ok[:, t]
    lines.append(f'  {t:5d} | {d_obs[:, t].max():12.3e} | {d_rew[:, t].max():12.3e} | '
                 f'{(pos[m, t].max() if m.any() else np.nan):12.4g} | {(ang[m, t].max() if m.any() else np.nan):10.3e} | '
                 f'{np.abs(sa[:, t, 12] - sb[:, t, 12]).max():10.3e} | {np.abs(sa[:, t, 15] - sb[:, t, 15]).max():9.2e}')
lines.append(f'largest over all decisions: obs {d_obs.max():.3e}, reward {d_rew.max():.3e}, position {np.nanmax(np.where(ok, pos, np.nan)):.4g} ft, '
             f'angle {np.nanmax(np.where(ok, ang, np.nan)):.3e} deg')
lines.append('per observation entry, largest |diff|: ' + ' '.join(f'{j}:{d_obs[..., j].max():.1e}' for j in range(12)))
for j, k in enumerate(keys):
    dd = np.abs(sa[..., j] - sb[..., j])[ok]
    lines.append(f'  state {k:16s} max diff {dd.max():.3e}')
text = '\n'.join(lines)
print(text)
if 'out' in opts:
    open(opts['out'], 'w').write(text + '\n')
