"""Animate the flights saved by track_chart.py: one GIF per aircraft (3D track + pitch/heading/speed vs target)."""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.mplot3d.art3d import Line3DCollection

DIR = '/home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane/renders/realistic_v1/figures'
D = np.load(f'{DIR}/track_chart.npz')
DT, FPS, MAX_FRAMES = 0.02, 20, 200

for f in ('Regular', 'Bold'):
    font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{f}.ttc')
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})
SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e6e5e1'
ACTUAL, TARGET, OK, FAIL = '#2a78d6', '#eb6834', '#1baf7a', '#e34948'
cmap = LinearSegmentedColormap.from_list('blue_seq', ['#86b6ef', '#3987e5', '#1c5cab', '#0d366b'])
TOL = dict(pitch=5.0, heading=5.0, vt=20.0)
wrap = lambda d: (d + 180) % 360 - 180

planes = [int(a) - 1 for a in sys.argv[1:]] or range(len(D['ok']))
for i in planes:
    ok, t_end, reason = bool(D['ok'][i]), float(D['t_end'][i]), str(D['reason'][i])
    k = int(round(t_end / DT))
    tt = np.arange(1, k + 1) * DT
    e, n, z = D['e'][:k, i], D['n'][:k, i], D['alt'][:k, i]
    tp, th = np.degrees(D['target_pitch'][i]), np.degrees(D['target_heading'][i])
    tv = float(D['target_vt'][i])
    series = [('pitch', np.degrees(D['pitch'][:k, i]), tp, '°', TOL['pitch']),
              ('heading', th + wrap(np.degrees(D['heading'][:k, i]) - th), th, '°', TOL['heading']),
              ('속도', D['vt'][:k, i], tv, ' ft/s', TOL['vt'])]
    stride = max(1, k // MAX_FRAMES)
    frames = list(range(stride - 1, k, stride))
    if frames[-1] != k - 1:
        frames.append(k - 1)
    speedup = stride * DT * FPS

    fig = plt.figure(figsize=(13, 6.4), facecolor=SURFACE)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.1, 1], hspace=0.22, wspace=0.08,
                          left=0.02, right=0.97, top=0.83, bottom=0.08)
    ax = fig.add_subplot(gs[:, 0], projection='3d')
    ax.set_facecolor(SURFACE)
    pts = np.stack([e, n, z], 1)
    span = max(np.ptp(e), np.ptp(n), np.ptp(z), 3000)
    d = np.array([np.cos(np.radians(tp)) * np.sin(np.radians(th)),
                  np.cos(np.radians(tp)) * np.cos(np.radians(th)), np.sin(np.radians(tp))]) * span * 0.6
    tip = pts[0] + d
    ax.plot(*zip(pts[0], tip), color=TARGET, linestyle=(0, (4, 3)), linewidth=2, label='목표 방향')
    ax.scatter(*tip, s=70, marker='*', color=TARGET, depthshade=False)
    ax.scatter(*pts[0], s=45, color='#ffffff', edgecolor=INK, linewidth=1.2, depthshade=False)
    allp = np.vstack([pts, tip])
    for setter, col in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)):
        c = (allp[:, col].min() + allp[:, col].max()) / 2
        setter(c - span * 0.6, c + span * 0.6)
    ax.set_xlabel('동쪽 (ft)', fontsize=8, color=INK2, labelpad=4)
    ax.set_ylabel('북쪽 (ft)', fontsize=8, color=INK2, labelpad=4)
    ax.set_zlabel('고도 (ft)', fontsize=8, color=INK2, labelpad=6)
    ax.tick_params(labelsize=7, colors=INK2, pad=0)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor('#f3f2ef'); axis.pane.set_edgecolor(GRID)
    ax.view_init(elev=20, azim=-60)
    trail = Line3DCollection([], cmap=cmap, norm=Normalize(0, t_end), linewidth=2.4)
    ax.add_collection(trail)
    plane, = ax.plot([], [], [], marker='^', markersize=10, color=ACTUAL, markeredgecolor=INK, linestyle='')
    seg_all = np.stack([pts[:-1], pts[1:]], 1)

    lines, cursors, readouts = [], [], []
    for j, (name, y, tgt, unit, tol) in enumerate(series):
        a2 = fig.add_subplot(gs[j, 1])
        a2.set_facecolor(SURFACE)
        a2.axhspan(tgt - tol, tgt + tol, color=TARGET, alpha=0.13, linewidth=0)
        a2.axhline(tgt, color=TARGET, linestyle=(0, (4, 3)), linewidth=1.6)
        lines.append(a2.plot([], [], color=ACTUAL, linewidth=2)[0])
        cursors.append(a2.axvline(0, color=INK2, linewidth=0.8, alpha=0.5))
        readouts.append(a2.text(0.995, 0.95, '', transform=a2.transAxes, ha='right', va='top', fontsize=8.5,
                                color=INK, bbox=dict(boxstyle='round,pad=0.25', fc=SURFACE, ec='none', alpha=0.85)))
        a2.set_xlim(0, t_end)
        lo, hi = min(y.min(), tgt - tol), max(y.max(), tgt + tol)
        a2.set_ylim(lo - (hi - lo) * 0.12, hi + (hi - lo) * 0.12)
        for side in ('top', 'right', 'left'):
            a2.spines[side].set_visible(False)
        a2.spines['bottom'].set_color(GRID)
        a2.tick_params(labelsize=7.5, colors=INK2, length=0)
        a2.grid(axis='y', color=GRID, linewidth=0.7)
        a2.set_ylabel(name, fontsize=8.5, color=INK2)
        if j < 2:
            a2.set_xticklabels([])
        else:
            a2.set_xlabel('시간 (초)', fontsize=8, color=INK2)

    fig.text(0.02, 0.965, f'비행기 {i + 1}  ·  목표: pitch {tp:+.0f}°, heading {th:+.0f}°, 속도 {tv:.0f} ft/s'
             f'  ·  최종 정책 (총 약 {300 + (int(D["it"]) + 1) * 6}M 스텝)', fontsize=13, fontweight='bold', color=INK)
    fig.text(0.02, 0.925, '파랑 = 실제 · 주황 점선/★ = 목표 · 주황 띠 = 성공 허용 범위 (세 값이 동시에 띠 안에 들어오면 성공)'
             f'  ·  {speedup:.1f}배속', fontsize=9, color=INK2)
    status = fig.text(0.02, 0.885, '', fontsize=11, fontweight='bold', color=INK)

    def update(fi):
        s = frames[fi]
        trail.set_segments(seg_all[:s])
        trail.set_array(tt[:s])
        plane.set_data([e[s]], [n[s]])
        plane.set_3d_properties([z[s]])
        inside = []
        for (name, y, tgt, unit, tol), ln, cur, txt in zip(series, lines, cursors, readouts):
            ln.set_data(tt[:s + 1], y[:s + 1])
            cur.set_xdata([tt[s]])
            inside.append(abs(y[s] - tgt) < tol)
            txt.set_text(f'{y[s]:.0f}{unit} / 목표 {tgt:.0f}{unit}  {"(범위 안)" if inside[-1] else ""}')
        if s == k - 1:
            plane.set_color(OK if ok else FAIL)
            status.set_text(f'[성공] {t_end:.1f}초에 세 목표 동시 도달' if ok else
                            f'[실패] {t_end:.0f}초 안에 도달 못함' if 'unreach' in reason else
                            f'[실패] {t_end:.1f}초, {reason}')
            status.set_color(OK if ok else FAIL)
        else:
            status.set_text(f't = {tt[s]:5.1f}초   범위 안: {sum(inside)}/3')
            status.set_color(INK)
        return []

    hold = [len(frames) - 1] * (FPS * 2)  # keep the final frame on screen for 2 s
    ani = FuncAnimation(fig, update, frames=list(range(len(frames))) + hold, interval=1000 / FPS, blit=False)
    out = f'{DIR}/track_anim_plane{i + 1}.gif'
    ani.save(out, writer=PillowWriter(fps=FPS), dpi=80, savefig_kwargs={'facecolor': SURFACE})
    plt.close(fig)
    print(out, f'{len(frames)} frames, {speedup:.1f}x', flush=True)
