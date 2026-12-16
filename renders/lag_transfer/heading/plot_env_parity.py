"""
Figure for the report section on LAGHeadingEnv vs LAG's HeadingTask (verification method and results).

Reads only saved recordings, nothing is re-flown:
- results/smoke_lag.npz vs smoke_np2.npz (before the CAS fix) and smoke_np3.npz (after): 4 envs x 300 decisions,
  same seeds and open-loop actions (WORKLOG item 1);
- results/openloop_lag_s100.npz vs openloop_np_cpu_s100.npz: 32 envs x 1500 decisions (300 s), for episode ends and
  new targets (WORKLOG item 3).

    python renders/lag_transfer/heading/plot_env_parity.py
Writes results/env_parity_fig.png and results/env_parity_fig.txt.
"""
import importlib.util
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
RES = os.path.join(HERE, 'results')
spec = importlib.util.spec_from_file_location('a1', os.path.join(HERE, '..', 'scripts', 'attempt1_before_after.py'))
argv = sys.argv
a1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a1)                       # shared styles and colours only
sys.argv = argv
plt = a1.plt
R_EARTH = 20925646.0
GREY = a1.MUTED


def mach(state):
    """Mach from the recorded altitude (ft) and body speeds (ft/s), standard atmosphere (approximation for the plot)."""
    h = state[..., 2]
    T = np.where(h < 36089.0, 288.15 - 0.0019812 * h, 216.65)
    a = np.sqrt(1.4 * 287.053 * T) / 0.3048
    return np.sqrt((state[..., 6:9] ** 2).sum(-1)) / a


def position_ft(sa, sb):
    return np.sqrt(((sa[..., 0] - sb[..., 0]) * R_EARTH) ** 2
                   + ((sa[..., 1] - sb[..., 1]) * R_EARTH * np.cos(sa[..., 0])) ** 2 + (sa[..., 2] - sb[..., 2]) ** 2)


def main():
    L = np.load(os.path.join(RES, 'smoke_lag.npz'))
    B = np.load(os.path.join(RES, 'smoke_np2.npz'))       # before the CAS fix
    A = np.load(os.path.join(RES, 'smoke_np3.npz'))       # after
    OL, ON = (np.load(os.path.join(RES, f)) for f in ('openloop_lag_s100.npz', 'openloop_np_cpu_s100.npz'))

    M = mach(L['state'])
    cas_before = np.abs(L['obs'][..., 11] - B['obs'][..., 11])
    cas_after = np.abs(L['obs'][..., 11] - A['obs'][..., 11])
    ok = ~L['done'] & ~A['done']                          # the state after a restart is recorded differently
    d_obs = np.abs(L['obs'] - A['obs']).max(-1)
    d_rew = np.abs(L['reward'] - A['reward'])
    d_pos = np.where(ok, position_ft(L['state'], A['state']), np.nan)
    t = np.arange(L['done'].shape[1]) * 0.2

    # 300 s run: episode ends and targets reached (a target change not at a restart; record 0 -> 1 is the first draw)
    dL, dN = OL['done'], ON['done']
    sL, sN = OL['state'], ON['state']
    okO = ~dL & ~dN
    d_tgt = np.abs(sL[..., 12:15] - sN[..., 12:15])
    reached = 0
    for i in range(dL.shape[0]):
        ch = np.nonzero(np.abs(np.diff(sL[i, :, 12:15], axis=0)).max(-1) > 1e-9)[0] + 1
        reached += sum(1 for c in ch if c > 1 and not dL[i, c - 1] and not dL[i, c])

    lines = ['LAGHeadingEnv (NeuralPlane, lag_f16) vs LAG SingleControlEnv(1/heading), same seeds and actions',
             f'smoke 4 envs x 300 decisions: before the CAS fix, obs[11] (vc) max diff {cas_before.max():.3e} '
             f'(at M >= 1: {cas_before[M >= 1].max():.3e}, at M < 1: {cas_before[M < 1].max():.3e})',
             f'after the fix: obs max {d_obs.max():.3e} (obs[11] {cas_after.max():.3e}), reward max {d_rew.max():.3e} '
             f'(exactly 0 in {np.mean(d_rew == 0) * 100:.0f}% of decisions), position max {np.nanmax(d_pos):.3e} ft, '
             f'episode ends equal {bool((L["done"] == A["done"]).all())}',
             f'300 s run 32 envs x 1500 decisions: episodes ended {int(dL.sum())} (LAG) / {int(dN.sum())} (NeuralPlane), '
             f'same decisions {bool((dL == dN).all())}; targets reached and redrawn {reached}; '
             f'target diff heading {d_tgt[..., 0][okO].max():.1e} deg, altitude {d_tgt[..., 1][okO].max():.1e} ft, '
             f'speed {d_tgt[..., 2][okO].max():.1e} m/s',
             'Mach in panel (a) is computed from recorded altitude and speed with the standard atmosphere (plot only).']
    text = '\n'.join(lines)
    print(text)
    with open(os.path.join(RES, 'env_parity_fig.txt'), 'w') as f:
        f.write(text + '\n')

    fig = plt.figure(figsize=(14, 12.5), facecolor=a1.SURFACE)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.15, 1, 1.05], hspace=0.5, wspace=0.28,
                          left=0.07, right=0.98, top=0.9, bottom=0.06)
    floor = 1e-16

    # (a) CAS before / after against Mach
    x = fig.add_subplot(gs[0, :])
    a1.style(x, '(가) 교정대기속도(관측값 12번) 차이와 마하 수: 계산식 수정 전후', '|LAG − NeuralPlane|')
    x.axvspan(1.0, M.max() + 0.05, color=a1.GRID, alpha=0.55, linewidth=0)
    x.axvline(1.0, color=a1.AXIS, linewidth=1)
    x.scatter(M.ravel(), np.maximum(cas_before.ravel(), floor), s=10, color=a1.ORANGE, alpha=0.75, linewidths=0,
              label='수정 전 (아음속 공식만 사용)')
    x.scatter(M.ravel(), np.maximum(cas_after.ravel(), floor), s=10, color=a1.BLUE, alpha=0.75, linewidths=0,
              label='수정 후 (마하 1 이상은 Rayleigh 피토관 공식)')
    x.set_yscale('log')
    x.set_ylim(floor / 3, 0.1)
    x.set_xlim(M.min() - 0.03, M.max() + 0.05)
    x.set_xlabel('마하 수', fontsize=9, color=a1.INK2)
    x.text(1.01, 0.5, '초음속 영역 (마하 1 이상)', transform=x.get_xaxis_transform(), fontsize=9, color=a1.INK2)
    x.annotate(f'최대 {cas_before.max():.1e}', xy=(M.ravel()[cas_before.argmax()], cas_before.max()),
               xytext=(-40, -38), textcoords='offset points', fontsize=8.5, color=a1.INK2, va='center',
               arrowprops=dict(arrowstyle='-', color=GREY, linewidth=0.8))
    x.text(0.01, 0.30, f'수정 후 최대 {cas_after.max():.1e}', transform=x.transAxes, fontsize=8.5, color=a1.INK2)
    x.legend(fontsize=8.5, frameon=False, labelcolor=a1.INK2, loc='upper left', markerscale=1.8)

    # (b) after the fix: obs, reward, position over the 60 s
    ends = sorted(set((np.nonzero(L['done'])[1] * 0.2).tolist()))
    for k, (title, unit, y, note) in enumerate((
            ('(나) 관측값 12개 중 최대 차이', '|차이|', d_obs, None),
            ('Reward 차이', '|차이|', d_rew, f'빈 구간 = 차이 0 (전체의 {np.mean(d_rew == 0) * 100:.0f}%)'),
            ('기체 위치 차이', 'ft', d_pos, None))):
        x = fig.add_subplot(gs[1, k])
        a1.style(x, title, unit)
        for e in ends:
            x.axvline(e, color=a1.GRID, linewidth=1.2, zorder=0)
        for i in range(y.shape[0]):
            yy = np.where(y[i] > 0, y[i], np.nan)
            x.plot(t, yy, color=a1.BLUE, linewidth=1.1, alpha=0.85)
        x.set_yscale('log')
        x.set_ylim(1e-16, 1e-4)
        x.axhline(np.nanmax(y), color=GREY, linewidth=0.8, linestyle=(0, (3, 2)))
        x.text(0.98, 0.95, f'최대 {np.nanmax(y):.1e}', transform=x.transAxes, ha='right', va='top', fontsize=8.5,
               color=a1.INK2)
        if note:
            x.text(0.98, 0.04, note, transform=x.transAxes, ha='right', va='bottom', fontsize=8, color=a1.INK2)
        x.set_xlabel('시간 (초), 4대, 세로 줄 = 에피소드 종료', fontsize=8.5, color=a1.INK2)

    # (c) 300 s run: target heading and episode ends, LAG vs NeuralPlane, for envs with targets reached
    show = (1, 3, 4)
    for k, i in enumerate(show):
        x = fig.add_subplot(gs[2, k])
        a1.style(x, ('(다) 300초 실행, ' if k == 0 else '') + f'{i + 1}번 기체의 목표 방향', '목표 방향 (도)')
        tt = np.arange(dL.shape[1]) * 0.2
        hold = lambda y, d: np.where(d, np.roll(y, 1), y)   # a restart row holds the new episode's start on one side
        yL, yN = hold(sL[i, :, 12], dL[i]), hold(sN[i, :, 12], dN[i])
        x.step(tt[1:], yL[1:], where='post', color=a1.ORANGE, linewidth=3.2, alpha=0.55, label='LAG')
        x.step(tt[1:], yN[1:], where='post', color=a1.BLUE, linewidth=1.1, linestyle=(0, (4, 2)),
               label='NeuralPlane')
        eL, eN = np.nonzero(dL[i])[0], np.nonzero(dN[i])[0]
        x.scatter(eL * 0.2, np.full(len(eL), -18), s=70, facecolors='none', edgecolors=a1.ORANGE, linewidths=1.6)
        x.scatter(eN * 0.2, np.full(len(eN), -18), s=26, marker='x', color=a1.BLUE, linewidths=1.3)
        x.set_ylim(-32, 375)
        x.set_xlabel('시간 (초), 아래 표시 = 에피소드 종료 (○ LAG, × NeuralPlane)', fontsize=8, color=a1.INK2)
        if k == 0:
            x.legend(fontsize=8.5, frameon=False, labelcolor=a1.INK2, loc='upper right', ncol=2)

    fig.suptitle('LAGHeadingEnv와 LAG HeadingTask 비교 (같은 시드, 같은 행동)', x=0.012, ha='left', fontsize=13,
                 color=a1.INK, fontweight='bold')
    fig.text(0.012, 0.935,
             f'(가)(나) 4대 × 300결정(60초).  (다) 32대 × 1,500결정(300초): 에피소드 종료 {int(dL.sum())}회가 모두 같은 결정에서 '
             f'일어나고, 목표 도달 후 새로 뽑힌 목표 {reached}회의 차이는 {d_tgt[okO].max():.1e} 이하',
             fontsize=9.5, color=a1.INK2)
    fig.savefig(os.path.join(RES, 'env_parity_fig.png'), dpi=150, facecolor=a1.SURFACE)


if __name__ == '__main__':
    main()
