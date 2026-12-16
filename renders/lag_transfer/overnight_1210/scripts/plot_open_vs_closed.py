"""Open loop vs closed loop, 600 s, 64 aircraft (report 6.5, user request 2026-12-16). Reads saved results only.

  open loop  : results/parity_long_64x600s_seed0_fbw0.pt (one pilot flies JSBSim; lag_f16 gets the same commands)
  closed loop: results/parity_long_closed_64x600s_seed0_fbw0_fuelfix.pt (every simulator has its own copy of the pilot)
The JSBSim flight is identical in both files (checked here).

(a) aircraft still flying (at or above 1,000 ft and finite), second by second
(b) one aircraft, open loop: altitude of JSBSim and lag_f16 CPU against the target altitude
(c) the same aircraft, closed loop

    python renders/lag_transfer/overnight_1210/scripts/plot_open_vs_closed.py [aircraft=54]
Writes results/open_vs_closed_600s.png and .txt.
"""
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.realpath(__file__))
RES = os.path.join(HERE, '..', 'results')
opts = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
AC = int(opts.get('aircraft', 54))
for f in ('Regular', 'Bold'):
    font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{f}.ttc')
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})
SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
JSBC, NPC, NPC2, TGT = '#eb6834', '#2a78d6', '#8fb8ec', '#898781'


def style(ax, title, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc='left', fontsize=11, color=INK, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(AXIS)


def lost_at(r):
    bad = (r[:, :, 2] < 1000) | ~np.isfinite(r).all(-1)
    return np.where(bad.any(0), bad.argmax(0), len(r))


def main():
    O = torch.load(os.path.join(RES, 'parity_long_64x600s_seed0_fbw0.pt'), weights_only=False)
    C = torch.load(os.path.join(RES, 'parity_long_closed_64x600s_seed0_fbw0_fuelfix.pt'), weights_only=False)
    o = {k: np.asarray(v, dtype=float) for k, v in O['rec'].items()}
    c = {k: np.asarray(v, dtype=float) for k, v in C['rec'].items()}
    same = float(np.nanmax(np.abs(o['jsbsim'] - c['jsbsim'])))
    T = len(o['jsbsim'])
    t = np.arange(1, T + 1)
    flying = lambda r: (np.arange(T)[:, None] < lost_at(r)[None, :]).sum(1)
    n = {('open', k): flying(v) for k, v in o.items()}
    n.update({('closed', k): flying(v) for k, v in c.items()})
    tgt = np.asarray(C['targets']['h'], dtype=float)[:, AC]
    lo = lost_at(o['cpu'])[AC]

    fig, ax = plt.subplots(3, 1, figsize=(12, 11.5), facecolor=SURFACE, sharex=True,
                           gridspec_kw=dict(height_ratios=[1, 1.1, 1.1], hspace=0.32, top=0.93))
    # (a)
    a = ax[0]
    a.plot(t, n[('open', 'jsbsim')], color=JSBC, lw=5, alpha=0.55, solid_capstyle='round', label='JSBSim (두 시험 모두)')
    a.plot(t, n[('closed', 'cpu')], color=NPC, lw=2, label='lag_f16 폐루프 (CPU, GPU 같음)')
    a.plot(t, n[('open', 'cpu')], color=NPC, lw=2, ls=(0, (5, 3)), label='lag_f16 개방루프 CPU')
    a.plot(t, n[('open', 'cuda')], color=NPC2, lw=2, ls=(0, (5, 3)), label='lag_f16 개방루프 GPU')
    a.set_ylim(-3, 70)
    a.set_yticks([0, 16, 32, 48, 64])
    a.text(598, 61, '폐루프: 600초 동안 64대 모두 비행', ha='right', va='top', fontsize=9.5, color=NPC, fontweight='bold')
    k = 300
    a.annotate(f'개방루프: {k}초에 {n[("open", "cpu")][k - 1]}대, 600초에 {n[("open", "cpu")][-1]}대',
               xy=(k, n[('open', 'cpu')][k - 1]), xytext=(40, 30), fontsize=9.5, color=INK2,
               arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
    a.legend(loc='lower left', fontsize=8.5, frameon=False, ncol=2, bbox_to_anchor=(0, 0.0))
    style(a, '(가) 계속 비행 중인 기체 수 (64대 중, 1,000 ft 이상이고 계산이 정상인 기체)', '기체 수')

    # (b), (c)
    for axx, (r, title) in zip(ax[1:], [(o, f'(나) {AC}번 기체, 개방루프: lag_f16이 JSBSim에 맞춘 명령을 그대로 받음'),
                                        (c, f'(다) 같은 {AC}번 기체, 폐루프: 각자 자기 상태를 보고 조종')]):
        axx.plot(t, tgt / 1000, color=TGT, lw=1.4, ls=(0, (2, 2)), label='목표 고도')
        axx.plot(t, r['jsbsim'][:, AC, 2] / 1000, color=JSBC, lw=5, alpha=0.55, solid_capstyle='round', label='JSBSim')
        h = r['cpu'][:, AC, 2] / 1000
        axx.plot(t, np.where(np.isfinite(h), h, np.nan), color=NPC, lw=2, label='lag_f16 CPU')
        axx.axhline(1, color=MUTED, lw=0.8)
        axx.text(4, 1.6, '1,000 ft', fontsize=8, color=MUTED)
        axx.set_ylim(-5, 42)
        axx.legend(loc='upper right', fontsize=8.5, frameon=False, ncol=3)
        style(axx, title, '고도 (kft)')
    ax[1].plot([lo], [1], marker='X', ms=11, color=INK, zorder=5)
    ax[1].annotate(f'{lo}초: 1,000 ft 아래로 이탈 → 이후 계산 발산', xy=(lo, 1), xytext=(lo + 25, 8),
                   fontsize=9.5, color=INK, arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
    gap = np.sqrt(((c['cpu'][:, AC, 0] - c['jsbsim'][:, AC, 0]) * 20925646.0) ** 2
                  + ((c['cpu'][:, AC, 1] - c['jsbsim'][:, AC, 1]) * 20925646.0 * np.cos(c['jsbsim'][:, AC, 0])) ** 2
                  + (c['cpu'][:, AC, 2] - c['jsbsim'][:, AC, 2]) ** 2)
    herr = lambda r: np.mean(np.abs(r[10:, AC, 2] - tgt[10:]))
    ax[2].text(8, -3.3, f'폐루프 600초: 위치 차이 {gap[-1]:,.0f} ft까지 벌어지지만, 목표 고도 오차 평균 '
               f'JSBSim {herr(c["jsbsim"]):,.0f} ft, lag_f16 {herr(c["cpu"]):,.0f} ft',
               fontsize=9, color=INK2)
    ax[2].set_xlabel('비행 시간 (초)', fontsize=9, color=INK2)
    ax[2].set_xlim(0, 600)
    fig.suptitle('개방루프와 폐루프 600초 비교: 64대, 같은 출발 조건과 목표', x=0.06, ha='left', fontsize=13,
                 color=INK, fontweight='bold', y=0.975)
    out = os.path.join(RES, 'open_vs_closed_600s.png')
    fig.savefig(out, dpi=150, bbox_inches='tight', facecolor=SURFACE)
    lines = [f'open vs closed loop 600 s, 64 aircraft; JSBSim flight identical in both files: max diff {same}',
             'aircraft still flying (>= 1,000 ft and finite) at 120 / 180 / 240 / 300 / 420 / 600 s:']
    for key in [('open', 'jsbsim'), ('open', 'cpu'), ('open', 'cuda'), ('closed', 'jsbsim'), ('closed', 'jsbsim_pert'),
                ('closed', 'cpu'), ('closed', 'cuda')]:
        lines.append(f'  {key[0]:6s} {key[1]:11s}: ' + ' / '.join(str(n[key][s - 1]) for s in (120, 180, 240, 300, 420, 600))
                     + f'  (first lost at {int(np.argmax(n[key] < 64)) + 1 if (n[key] < 64).any() else "-"} s)')
    lines.append(f'example aircraft {AC}: open-loop lag_f16 CPU lost at {lo} s; closed loop: position gap at 600 s '
                 f'{gap[-1]:.0f} ft, mean |alt - target| 10-600 s JSBSim {herr(c["jsbsim"]):.0f} ft, '
                 f'lag_f16 CPU {herr(c["cpu"]):.0f} ft')
    with open(out.replace('.png', '.txt'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('wrote', out)


if __name__ == '__main__':
    main()
