"""
Render 3D figures / mp4 replays (traj3d.py) of fights saved in a branch_scan.py pickle, without simulating again.

    python renders/lag_transfer/robust/scripts/render_from_pkl.py <scan.pkl> <out_dir> <title tag> [fights=0,5] [top=N]
        [video=1] [speed=10]

fights=  : fight indices to render; top=N instead picks the N fights where red manoeuvres most (total heading change)
           among the fights whose red decisions never differ between the simulations (prints the ranking).
"""
import os
import pickle
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

for _f in ('Regular', 'Bold'):
    font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{_f}.ttc')
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', 'scripts'))
import acmi  # noqa: E402
import traj3d  # noqa: E402

PKL, OUT, TAG = sys.argv[1:4]
opts = dict(a.split('=', 1) for a in sys.argv[4:] if '=' in a)
d = pickle.load(open(PKL, 'rb'))
a, b = d['lag_f16'], d['jsbsim']
E = len(a[0]['fight_t'])


def turning_deg(frames, r):
    psi = np.unwrap([float(fr['att'][r][2]) for fr in frames if fr['alive'][r]])
    return float(np.degrees(np.abs(np.diff(psi)).sum())) if len(psi) > 1 else 0.0


if 'fights' in opts:
    fights = [int(x) for x in opts['fights'].split(',')]
else:
    rows = []
    for k in range(E):
        A, B = acmi.cut_first_fight(a, k), acmi.cut_first_fight(b, k)
        n = min(len(A), len(B))
        same = all(np.allclose(A[i]['action'][2 * k], B[i]['action'][2 * k], atol=1e-3) for i in range(n))
        rows.append((k, turning_deg(A, 2 * k), same, n * 0.2))
    rows.sort(key=lambda x: -x[1])
    print('fight, red total heading change (deg), same red decisions, length (s):')
    for k, tdeg, same, L in rows[:12]:
        print(f'  {k:2d} {tdeg:8.0f} {same} {L:.0f}')
    fights = [k for k, _, same, _ in rows if same][:int(opts.get('top', 2))]
os.makedirs(OUT, exist_ok=True)
stem0 = os.path.splitext(os.path.basename(PKL))[0]
for k in fights:
    runs = [dict(label='lag_f16', k=k, frames=acmi.cut_first_fight(a, k)),
            dict(label='LAG-JSBSim', k=k, frames=acmi.cut_first_fight(b, k))]
    t, g = traj3d.gap_km(*[traj3d.extract(r) for r in runs])
    gmax = max(np.nanmax(x) for x in g) * 1000
    title = f'교전 {k}: lag_f16 (실선) vs LAG-JSBSim (점선) · {TAG}'
    sub = f'두 시뮬레이션 간 최대 위치 차이 {gmax:.2f} m (빨강·파랑 중 큰 쪽, {t[-1]:.0f} s 동안)'
    stem = os.path.join(OUT, f'{stem0}_fight{k}')
    traj3d.plot_png(stem + '.png', runs, title, sub)
    traj3d.plot_html(stem + '.html', runs, title, sub)
    if int(opts.get('video', 1)):
        print('video:', traj3d.plot_video(stem + '.mp4', runs, title, sub, speed=float(opts.get('speed', 10))))
    print(f'fight {k}: largest gap {gmax:.3f} m -> {stem}.png/.html')
