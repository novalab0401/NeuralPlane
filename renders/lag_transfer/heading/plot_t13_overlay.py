"""
The closing picture of the report: the HeadingTask policy trained in NeuralPlane, flown in NeuralPlane (GPU) and in
LAG (JSBSim) from the same starts. Same look as renders/lag_transfer/policy_in_lag_trained_lag.png (the opening picture,
where the old policy flew differently in LAG), so the two can be put side by side.

Reads the T1-3 run (results/t13/lag_*.npz, np_gpu.npz; nothing is flown again) and writes
results/t13/t13_overlay.png and results/t13/t13_overlay.txt (the numbers quoted in the figure).

    python renders/lag_transfer/heading/plot_t13_overlay.py [env=<index>] [tracks=<n>]
    env: the flight drawn as time series (default 52: never branched, six target changes, 19,000-32,000 ft)
    tracks: how many never-branched, full-length flights to draw as ground tracks (default 12)
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.realpath(__file__))
RES = os.path.join(HERE, 'results', 't13')
for f in ('Regular', 'Bold'):
    font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{f}.ttc')
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})
SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
BLUE, ORANGE = '#2a78d6', '#eb6834'
R_FT = 20925646.0
ARGS = dict(x.split('=') for x in sys.argv[1:] if '=' in x)
ENV = int(ARGS.get('env', 52))
TRACKS = int(ARGS.get('tracks', 12))
T = 1000                                     # decisions of the first episode (200 s)


def load():
    lag = [np.load(os.path.join(RES, f'lag_{i}.npz')) for i in range(8)]
    npg = np.load(os.path.join(RES, 'np_gpu.npz'))
    keys = list(npg['keys'])
    get = lambda name: keys.index(name)
    ls = np.concatenate([d['state'] for d in lag])[:, :T]
    la = np.concatenate([d['action'] for d in lag])[:, :T]
    ld = np.concatenate([d['done'] for d in lag])[:, :T]
    return ls, la, ld, npg['state'][:, :T], npg['action'][:, :T], npg['done'][:, :T], get


def ne_km(s, get, lat0, lon0):
    """North and east (km) from a reference point."""
    n = (s[..., get('lat_rad')] - lat0) * R_FT * 0.0003048
    e = (s[..., get('lon_rad')] - lon0) * R_FT * np.cos(lat0) * 0.0003048
    return n, e


def gap_ft(a, b, get):
    lat, lon, h = get('lat_rad'), get('lon_rad'), get('h_ft')
    dn = (a[..., lat] - b[..., lat]) * R_FT
    de = (a[..., lon] - b[..., lon]) * R_FT * np.cos(a[..., lat])
    return np.sqrt(dn ** 2 + de ** 2 + (a[..., h] - b[..., h]) ** 2)


def style(ax, title, ylabel=None):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc='left', fontsize=11, color=INK, fontweight='bold')
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(AXIS)


def pair(ax, t, y_lag, y_np, target=None):
    """LAG wide and pale underneath, NeuralPlane thin and dashed on top: where they agree, one shows through the other."""
    if target is not None:
        ax.plot(t, target, color=MUTED, linewidth=1.3, linestyle=(0, (4, 3)), label='목표')
    ax.plot(t, y_lag, color=ORANGE, linewidth=5, alpha=0.55, solid_capstyle='round', label='LAG (JSBSim, CPU)')
    ax.plot(t, y_np, color=BLUE, linewidth=1.6, linestyle=(0, (5, 3)), label='NeuralPlane (lag_f16, GPU)')


def main():
    ls, la, ld, ns, na, nd, get = load()
    first_end = np.array([np.argmax(d[1:]) + 1 if d[1:].any() else T for d in ld])
    full = first_end >= T - 1
    same = (la[:, 1:] == na[:, 1:]).all(axis=(1, 2))
    gap = gap_ft(ls, ns, get)
    ok = np.arange(T)[None, :] < first_end[:, None]                  # first episode only
    gap = np.where(ok, gap, np.nan)
    pick = [i for i in range(ls.shape[0]) if same[i] and full[i]][:TRACKS]
    if ENV not in pick:
        pick = [ENV] + pick[:-1]
    i = ENV
    t = np.arange(T) * 0.2
    s, n = ls[i, 1:], ns[i, 1:]
    tt = t[1:]
    env_gap = np.nanmax(gap[i, 1:])
    pick_gap = np.nanmax(gap[pick, 1:])
    dist_km = np.nansum(np.sqrt(np.diff(ne_km(ls[i], get, 0, 0)[0]) ** 2 + np.diff(ne_km(ls[i], get, 0, 0)[1]) ** 2))

    fig = plt.figure(figsize=(15, 12.5), facecolor=SURFACE)
    gs = fig.add_gridspec(3, 2, height_ratios=[0.85, 1, 1], hspace=0.34, wspace=0.16)

    # ground tracks of several flights
    ax = fig.add_subplot(gs[0, :])
    style(ax, f'비행 경로 {len(pick)}대 (위에서 본 모습, 각자 출발점 기준)', '북쪽 (km)')
    for k, j in enumerate(pick):
        lat0, lon0 = ls[j, 1, get('lat_rad')], ls[j, 1, get('lon_rad')]
        a_n, a_e = ne_km(ls[j, 1:], get, lat0, lon0)
        b_n, b_e = ne_km(ns[j, 1:], get, lat0, lon0)
        off = k * 45.0                                                # side by side, 45 km apart
        ax.plot(a_e + off, a_n, color=ORANGE, linewidth=5, alpha=0.55, solid_capstyle='round',
                label='LAG (JSBSim, CPU)' if k == 0 else None)
        ax.plot(b_e + off, b_n, color=BLUE, linewidth=1.4, linestyle=(0, (5, 3)),
                label='NeuralPlane (lag_f16, GPU)' if k == 0 else None)
        ax.plot(off, 0, marker='o', markersize=5, color=INK2, linestyle='none', label='출발' if k == 0 else None)
        if j == i:
            ax.annotate('아래 그래프의 비행', (off, 0), xytext=(off, -22), fontsize=8.5, color=INK2, ha='center',
                        arrowprops=dict(arrowstyle='-', color=MUTED, linewidth=0.8))
    ax.set_xlabel('동쪽 (km, 비행마다 45 km씩 옆으로 옮겨 그림)', fontsize=9, color=INK2)
    ax.set_aspect('equal', adjustable='datalim')
    ax.legend(fontsize=9, frameon=False, labelcolor=INK2, loc='upper left', ncol=3)

    # one flight against its targets
    psi = np.degrees(np.unwrap(s[:, get('psi')]))
    psi_n = np.degrees(np.unwrap(n[:, get('psi')]))
    tgt = s[:, get('target_heading')].copy()
    tgt += 360 * np.round((psi - tgt) / 360)                         # the target written at the nearest equal angle
    ax = fig.add_subplot(gs[1, 0])
    style(ax, '방향', '도')
    pair(ax, tt, psi, psi_n, tgt)
    ax.legend(fontsize=8.5, frameon=False, labelcolor=INK2, loc='best')
    ax = fig.add_subplot(gs[1, 1])
    style(ax, '고도', 'ft')
    pair(ax, tt, s[:, get('h_ft')], n[:, get('h_ft')], s[:, get('target_alt_ft')])
    ax = fig.add_subplot(gs[2, 0])
    style(ax, '속도 (기체 앞 방향)', 'ft/s')
    pair(ax, tt, s[:, get('u_fps')], n[:, get('u_fps')], s[:, get('target_u_mps')] / 0.3048)
    ax.set_xlabel('시간 (초)', fontsize=9, color=INK2)
    ax = fig.add_subplot(gs[2, 1])
    style(ax, '뱅크 크기 (날개가 수평에서 기운 정도)', '도')
    pair(ax, tt, np.abs(np.degrees(s[:, get('phi')])), np.abs(np.degrees(n[:, get('phi')])))
    ax.set_xlabel('시간 (초)', fontsize=9, color=INK2)

    fig.suptitle('NeuralPlane에서 학습한 Policy를 NeuralPlane과 LAG에서 같은 출발 조건으로 날리면: 두 선이 하나로 겹친다',
                 x=0.012, ha='left', fontsize=13.5, color=INK, fontweight='bold', y=0.985)
    fig.text(0.012, 0.955,
             f'주황(굵은 선) = LAG, 파랑(점선) = NeuralPlane, 회색 점선 = 목표. 200초 동안 두 시뮬레이터의 행동 선택이 한 번도 다르지 않았다. '
             f'아래 비행(env {i})의 최대 위치 차이 {env_gap:.1e} ft, 위 {len(pick)}대 중 최대 {pick_gap:.1e} ft.',
             fontsize=9.5, color=INK2)
    out = os.path.join(RES, 't13_overlay.png')
    fig.savefig(out, dpi=130, facecolor=SURFACE, bbox_inches='tight')
    text = '\n'.join([
        f'env drawn as time series: {i}; ground tracks: {pick}',
        f'largest position gap over the first episode: env {i} {env_gap:.3e} ft, tracks {pick_gap:.3e} ft',
        f'env {i} ground distance flown in 200 s: {dist_km:.1f} km',
        f'never-branched envs: {int(same.sum())} of {len(same)}; '
        f'largest gap among them (first episode): {np.nanmax(gap[same, 1:]):.3f} ft',
    ])
    print(text)
    with open(os.path.join(RES, 't13_overlay.txt'), 'w') as f:
        f.write(text + '\n')


if __name__ == '__main__':
    main()
