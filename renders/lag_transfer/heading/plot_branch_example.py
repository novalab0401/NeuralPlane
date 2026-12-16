"""
One behaviour branch of the policy transfer, close up (report 7.5): env <env> of seeds 1000-1199, LAG vs NeuralPlane GPU.
Top four panels: the action index the policy chose on each axis (LAG thick orange, NeuralPlane dashed blue); the branch
(first different decision) is the vertical line. Bottom two: heading with its target, and the position gap (log).
Reads the saved rollouts only.

    python renders/lag_transfer/heading/plot_branch_example.py [env=84] [t0=95] [t1=200]
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.realpath(__file__))
RES = os.path.join(HERE, 'results')
opts = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
ENV, T0, T1 = int(opts.get('env', 84)), float(opts.get('t0', 95)), float(opts.get('t1', 200))
R, DT = 20925646.0, 0.2
for f in ('Regular', 'Bold'):
    font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{f}.ttc')
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})
SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
LAGC, NPC = '#eb6834', '#2a78d6'


def load(names):
    parts = [np.load(os.path.join(RES, n)) for n in names]
    return {k: np.concatenate([p[k] for p in parts], 0) for k in ('state', 'done', 'action')}


def style(ax, title, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc='left', fontsize=10.5, color=INK, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(AXIS)


def main():
    L = load([f't13/lag_{k}.npz' for k in range(8)])
    G = load(['t13/np_gpu.npz'])
    end = min(int(np.argmax(L['done'][ENV])) or 1000, int(np.argmax(G['done'][ENV])) or 1000)   # done row left out
    A, B = L['action'][ENV, :end].astype(int), G['action'][ENV, :end].astype(int)
    k = int((A != B).any(-1).argmax())
    t = np.arange(end) * DT
    w = (t >= T0) & (t <= T1)
    sa, sb = L['state'][ENV, :end], G['state'][ENV, :end]
    pos = np.sqrt(((sa[:, 0] - sb[:, 0]) * R) ** 2 + ((sa[:, 1] - sb[:, 1]) * R * np.cos(sa[:, 0])) ** 2
                  + (sa[:, 2] - sb[:, 2]) ** 2)
    unwrap = lambda x: np.degrees(np.unwrap(x))
    fig, ax = plt.subplots(3, 2, figsize=(15, 10.5), facecolor=SURFACE, sharex=True)
    names = [('보조익(aileron) 행동 번호', 0, 40), ('승강타(elevator) 행동 번호', 1, 40),
             ('방향타(rudder) 행동 번호', 2, 40), ('추력(throttle) 행동 번호', 3, 29)]
    for (title, c, top), x in zip(names, ax.flat[:4]):
        style(x, title, f'0–{top}')
        x.step(t[w], A[w, c], where='post', color=LAGC, linewidth=2.6, alpha=0.6, label='LAG (JSBSim, CPU)')
        x.step(t[w], B[w, c], where='post', color=NPC, linewidth=1.1, linestyle=(0, (3, 2)), label='NeuralPlane (lag_f16, GPU)')
        x.set_ylim(-1, top + 1)
        x.axvline(k * DT, color=INK2, linewidth=1, linestyle=':')
    ax[0, 0].legend(fontsize=8.5, frameon=False, labelcolor=INK2, loc='lower left')
    ax[0, 0].text(k * DT, 37, f' 첫 행동 차이 {k * DT:.1f}초', fontsize=8.5, color=INK2, va='center', bbox=dict(facecolor=SURFACE, edgecolor='none', pad=1))
    x = ax[2, 0]
    style(x, '방향', '도')
    th = sa[:, 12].copy()
    ha, hb = unwrap(sa[:, 5]), unwrap(sb[:, 5])
    th = th + 360 * np.round((ha - th) / 360)
    x.plot(t[w], th[w], color=MUTED, linewidth=1.3, linestyle=(0, (4, 3)), label='목표')
    x.plot(t[w], ha[w], color=LAGC, linewidth=2.6, alpha=0.6)
    x.plot(t[w], hb[w], color=NPC, linewidth=1.1, linestyle=(0, (3, 2)))
    x.axvline(k * DT, color=INK2, linewidth=1, linestyle=':')
    x.legend(fontsize=8.5, frameon=False, labelcolor=INK2, loc='upper left')
    x = ax[2, 1]
    style(x, '두 기체의 위치 차이 (로그 축)', 'ft')
    x.semilogy(t[w], np.maximum(pos[w], 1e-10), color=INK, linewidth=1.6)
    x.axvline(k * DT, color=INK2, linewidth=1, linestyle=':')
    x.axhline(3.28084, color=MUTED, linewidth=1, linestyle='--')
    x.text(T0 + 1, 3.28084 * 1.4, '1 m', fontsize=8, color=INK2)
    x.text(t[w][-1], pos[w][-1] * 1.5, f'{pos[w][-1]:.0f} ft ', fontsize=8.5, color=INK2, ha='right')
    for x in ax[2]:
        x.set_xlabel('시간 (초)', fontsize=9, color=INK2)
    diff = (A[k:] != B[k:]).any(-1).mean()
    fig.suptitle(f'행동 분기 확대: env {ENV} (seed {1000 + ENV}). 첫 차이 이후 결정의 {diff:.0%}에서 행동이 달랐지만, '
                 f'방향은 같은 목표를 따라갔고 위치 차이는 {pos[k:].max():.0f} ft(≈{pos[k:].max() * 0.3048:.0f} m) 이내',
                 x=0.012, ha='left', fontsize=12.5, color=INK, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    out = os.path.join(RES, f'branch_example_env{ENV}.png')
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    print('saved', out, '; branch at', k * DT, 's; axes', [c for c in range(4) if A[k, c] != B[k, c]],
          'LAG', A[k].tolist(), 'NP', B[k].tolist(), '; share different after', round(diff, 3), '; max gap', pos[k:].max())


if __name__ == '__main__':
    main()
