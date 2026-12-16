"""Overlap of branched env sets (T1-3 supplementary, 2026-12-13): are the envs that branch NeuralPlane vs LAG the same
envs that branch LAG vs LAG under tiny perturbations, or NeuralPlane CPU vs GPU? Writes results/t13_supp/overlap.txt"""
import os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
T13, SUP = os.path.join(H, 'results/t13'), os.path.join(H, 'results/t13_supp')
def act(paths): return np.concatenate([np.load(p)['action'] for p in paths], 0)
def lag8(folder, tag): return act([os.path.join(folder, f'{tag}_{k}.npz') for k in range(8)])
def br(a, b): return set(np.flatnonzero((a != b).any(-1).any(1)).tolist())
L = lag8(T13, 'lag')
sets = {'NP GPU': br(L, act([os.path.join(T13, 'np_gpu.npz')])), 'NP CPU': br(L, act([os.path.join(SUP, 'np_cpu_s1000.npz')])),
        'floor 1e-9': br(L, lag8(T13, 'floor'))}
for e in ('1e-10', '1e-11', '1e-12', '1e-13'):
    sets[f'wind {e}'] = br(L, lag8(SUP, f'sweep{e}_s1000'))
sets['NP CPU vs GPU'] = br(act([os.path.join(T13, 'np_gpu.npz')]), act([os.path.join(SUP, 'np_cpu_s1000.npz')]))
any_lag = set().union(*[sets[k] for k in sets if k.startswith('floor') or k.startswith('wind')])
lines = ['branched env sets, seeds 1000-1199 (against the same LAG run unless named)']
for k, s in sets.items():
    lines.append(f'  {k:14s}: {len(s):3d} envs; shared with NP GPU {len(s & sets["NP GPU"]):3d}; '
                 f'inside the union of LAG-vs-LAG sets {len(s & any_lag):3d}')
lines.append(f'  union of all LAG-vs-LAG perturbation sets: {len(any_lag)} envs')
lines.append(f'  NP GPU branched envs that never branched in any LAG-vs-LAG run: {sorted(sets["NP GPU"] - any_lag)}')
t = '\n'.join(lines); print(t); open(os.path.join(SUP, 'overlap.txt'), 'w').write(t + '\n')
# seeds 2000-2199 and the two envs outside the LAG-vs-LAG union
L2, N2, F2 = lag8(SUP, 'lag_s2000'), act([os.path.join(SUP, 'np_gpu_s2000.npz')]), lag8(SUP, 'floor_s2000')
a, b = br(L2, N2), br(L2, F2)
more = [f'seeds 2000-2199: NP GPU branched {len(a)}, floor 1e-9 branched {len(b)}, shared {len(a & b)}']
G = act([os.path.join(T13, 'np_gpu.npz')])
for i in sorted(sets['NP GPU'] - any_lag):
    d = (L[i] != G[i]).any(-1)
    more.append(f'  env {i}: NP vs LAG first differs at decision {int(d.argmax())} ({d.argmax() * 0.2:.1f} s)')
t2 = '\n'.join(more); print(t2); open(os.path.join(SUP, 'overlap.txt'), 'a').write(t2 + '\n')
