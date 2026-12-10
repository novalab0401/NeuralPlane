"""
Before / after picture of lag_f16 vs LAG-JSBSim agreement: for each policy, the position gap between the two
simulations (same aircraft, same fight) over time for all recorded fights, before the port fixes and after.
Reads branch_scan.py pickles ({'lag_f16': trace, 'jsbsim': trace}); no simulation is run.

    python renders/lag_transfer/robust/scripts/match_summary.py <out.png> "<label>|<before.pkl>|<after.pkl>" ...

Each thin line is one aircraft (red and blue of one fight); the bold lines are the median and the 90th percentile
over aircraft still flying in both. A gap of 0 is drawn at the 1 mm floor. Also writes <out>.txt with the numbers.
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

SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
FIGHT_LINE = '#b9b7ae'
MEDIAN, P90 = '#2a78d6', '#a3410f'
FLOOR = 1e-3                     # m
T_MARKS = (30, 60, 90, 120, 180, 240, 300)


def gaps(path):
    """t (s) and gap (m, nan when either aircraft is down or the fight is over), per aircraft: array (A, T)."""
    d = pickle.load(open(path, 'rb'))
    a, b = d['lag_f16'], d['jsbsim']
    E = len(a[0]['fight_t'])
    t_all = np.array([round(fr['t'], 3) for fr in a])
    out = np.full((2 * E, len(t_all)), np.nan)
    for k in range(E):
        A, B = acmi.cut_first_fight(a, k), acmi.cut_first_fight(b, k)
        n = min(len(A), len(B))
        for team in range(2):
            r = 2 * k + team
            for i in range(n):
                if A[i]['alive'][r] and B[i]['alive'][r]:
                    out[r, i] = float(np.linalg.norm(np.asarray(A[i]['pos'][r]) - np.asarray(B[i]['pos'][r])))
    return t_all, out


def stats(t, g):
    rows = []
    for tm in T_MARKS:
        i = int(np.argmin(np.abs(t - tm)))
        col = g[:, i][~np.isnan(g[:, i])]
        if len(col):
            rows.append((tm, len(col), np.median(col), np.percentile(col, 90), col.max()))
    return rows


def main():
    out = sys.argv[1]
    specs = [s.split('|') for s in sys.argv[2:]]
    data = [(lab, gaps(bp), gaps(ap)) for lab, bp, ap in specs]
    ymax = max(np.nanmax(g) for _, (_, gb), (_, ga) in data for g in (gb, ga))
    ymax = 10 ** np.ceil(np.log10(max(ymax, 1.0)))

    fig, axes = plt.subplots(len(data), 2, figsize=(13, 1.4 + 4.2 * len(data)), facecolor=SURFACE, squeeze=False,
                             sharey=True)
    lines = []
    for row, (lab, before, after) in enumerate(data):
        for col, ((t, g), when) in enumerate(((before, '수정 전 (원래 포트)'), (after, '수정 후 (버그 6개 수정)'))):
            ax = axes[row, col]
            ax.set_facecolor(SURFACE)
            ax.set_yscale('log')
            ax.set_ylim(FLOOR * 0.7, ymax)
            ax.set_xlim(0, 300)
            ax.grid(color=GRID, linewidth=0.8, which='major')
            ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
            for side in ('top', 'right', 'left'):
                ax.spines[side].set_visible(False)
            ax.spines['bottom'].set_color(AXIS)
            gc = np.where(np.isnan(g), np.nan, np.maximum(g, FLOOR))
            for r in range(gc.shape[0]):
                ax.plot(t, gc[r], color=FIGHT_LINE, linewidth=0.7, alpha=0.8, zorder=1)
            with np.errstate(all='ignore'):
                n_alive = np.sum(~np.isnan(gc), 0)
                med = np.where(n_alive >= 5, np.nanmedian(gc, 0), np.nan)
                p90 = np.where(n_alive >= 5, np.nanpercentile(gc, 90, 0), np.nan)
            l1, = ax.plot(t, p90, color=P90, linewidth=2.0, zorder=3)
            l2, = ax.plot(t, med, color=MEDIAN, linewidth=2.0, zorder=3)
            for y, txt in ((1.0, '1 m'), (1000.0, '1 km')):
                ax.axhline(y, color=AXIS, linewidth=0.9, linestyle=(0, (4, 3)), zorder=2)
                ax.text(298, y * 1.25, txt, ha='right', va='bottom', fontsize=8, color=MUTED)
            st = {tm: (m, p, x) for tm, _, m, p, x in stats(t, g)}
            note = '  ·  '.join(f'{tm} s: 90% {st[tm][1]:.0f} m / 최대 {st[tm][2]:.0f} m'
                                if st[tm][2] >= 1 else f'{tm} s: 최대 {st[tm][2] * 100:.1f} cm'
                                for tm in (120, 180) if tm in st)
            ax.set_title(f'{lab} — {when}', loc='left', fontsize=10.5, color=INK, fontweight='bold', pad=20)
            ax.text(0.0, 1.015, note, transform=ax.transAxes, fontsize=8.5, color=INK2, va='bottom')
            ax.set_xlabel('교전 시간 (s)', fontsize=9, color=INK2)
            if col == 0:
                ax.set_ylabel('lag_f16 ↔ LAG 위치 차이 (m, 로그)', fontsize=9, color=INK2)
            lines = [l2, l1]
    fig.legend(lines + [plt.Line2D([], [], color=FIGHT_LINE, linewidth=1)],
               ['중앙값', '90 백분위', '기체 하나 (교전 하나의 빨강/파랑)'],
               loc='lower left', bbox_to_anchor=(0.01, 0.0), ncol=3, frameon=False, fontsize=9, labelcolor=INK2)
    fig.suptitle('같은 정책, 같은 시작 조건: GPU 포트(lag_f16)와 LAG(JSBSim)가 같은 궤적을 나는가 — 40전',
                 x=0.01, y=1 - 0.12 / fig.get_figheight(), va='top', ha='left', fontsize=13, color=INK, fontweight='bold')
    fig.text(0.01, 1 - 0.55 / fig.get_figheight(), f'위치 차이 0은 바닥값 {FLOOR * 1000:.0f} mm에 그림. '
             '수정 전에는 수십 초 안에 m 단위로 벌어지고 한 번의 결정이 갈리면 km로 커졌다.',
             fontsize=9, color=INK2, ha='left')
    fig.tight_layout(rect=(0, 0.5 / fig.get_figheight(), 1, 1 - 0.85 / fig.get_figheight()))
    fig.savefig(out, dpi=150, facecolor=SURFACE)

    with open(os.path.splitext(out)[0] + '.txt', 'w') as f:
        for lab, before, after in data:
            for when, (t, g) in (('before', before), ('after', after)):
                f.write(f'{lab} {when}: position gap (m) median / 90th pct / max over aircraft flying in both\n')
                for tm, n, m, p, x in stats(t, g):
                    f.write(f'  {tm:4d} s ({n:2d} aircraft): {m:10.4f} / {p:10.4f} / {x:10.4f}\n')
    print('saved', out, 'and', os.path.splitext(out)[0] + '.txt')


if __name__ == '__main__':
    main()
