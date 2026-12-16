"""
Figure 6 of the formal report (section 3.6): NeuralPlane's own F-16 before and after the attempt-1 corrections,
each flown beside LAG's JSBSim F-16 by the same F16FlightControl with the same targets. Two columns only
(attempt 2 / lag_f16 is left out: it belongs to chapter 4).

Redraws from the flights saved by attempt1_before_after.py (attempt1_before_after.npz); nothing is re-flown and the
earlier attempt1_before_after.{png,txt,npz} are not touched.

    python renders/lag_transfer/scripts/attempt1_before_after_v2.py [plot=<start index, default 0>]
Writes renders/lag_transfer/attempt1_before_after_v2.png and attempt1_before_after_v2.txt.
"""
import importlib.util
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
PLOT = int(next((x.split('=')[1] for x in sys.argv[1:] if x.startswith('plot=')), 0))
spec = importlib.util.spec_from_file_location('a1', os.path.join(HERE, 'attempt1_before_after.py'))
a1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a1)                       # styles, colours, start conditions; its main() is not run
cf, plt = a1.cf, a1.plt
CASES = ('before', 'after')
TITLE = {'before': '보정 전 NeuralPlane F-16', 'after': '보정 후 NeuralPlane F-16 (F100 엔진, 공력 보정, 앞전 플랩)'}
NP_NAME = {'before': 'NeuralPlane F-16 (보정 전)', 'after': 'NeuralPlane F-16 (보정 후)'}


def main():
    out = os.path.dirname(HERE)
    z = np.load(os.path.join(out, 'attempt1_before_after.npz'))
    lag = {k[4:]: z[k] for k in z.files if k.startswith('lag_')}
    np_ = {c: {k[len(c) + 1:]: z[k] for k in z.files if k.startswith(c + '_')} for c in CASES}
    t = lag['t'][:, 0]
    early = t <= 80                               # before the 180 deg reversal

    lines = ["section 3.6 figure: same F16FlightControl and targets on both aircraft, 120 s 'hard' script",
             'case   start            | mean |dV| ft/s | max |dV| ft/s | max |dAlt| ft (all / <=80 s) | alt diff at 120 s | gap at 120 s m']
    for c in CASES:
        a = np_[c]
        dv, dh = np.abs(a['speed'] - lag['speed']), a['alt'] - lag['alt']
        g = a1.gap_km(a, lag) * 1000
        for i, (v, alt) in enumerate(cf.CONDS):
            lines.append(f'{c:6s} {v:4.0f} ft/s {alt:6.0f} ft | {dv[:, i].mean():14.1f} | {dv[:, i].max():13.0f} | '
                         f'{np.abs(dh[:, i]).max():12.0f} / {np.abs(dh[early, i]).max():6.0f}       | '
                         f'{dh[-1, i]:+17.0f} | {g[-1, i]:12.0f}')
    lines.append('800 ft/s start: LAG turns left and NeuralPlane right at the 180 deg reversal (80 s), so its gaps after '
                 '80 s are mostly that choice.')
    text = '\n'.join(lines)
    print(text)
    with open(os.path.join(out, 'attempt1_before_after_v2.txt'), 'w') as f:
        f.write(text + '\n')

    i = PLOT
    fig, ax = plt.subplots(4, 2, figsize=(14, 13), facecolor=a1.SURFACE, sharex=True)
    for col, c in enumerate(CASES):
        a = np_[c]
        h_np = np.degrees(np.unwrap(np.radians(a['heading'][:, i])))
        h_lag = np.degrees(np.unwrap(np.radians(lag['heading'][:, i])))
        h_lag += 360 * np.round((h_np[0] - h_lag[0]) / 360)
        for r, (title, unit, y_np, y_lag) in enumerate((
                ('방향', '도', h_np, h_lag),
                ('속도', 'ft/s', a['speed'][:, i], lag['speed'][:, i]),
                ('고도', 'ft', a['alt'][:, i], lag['alt'][:, i]))):
            x = ax[r, col]
            a1.style(x, f'{TITLE[c]}\n{title}' if r == 0 else title, unit)
            x.plot(t, y_lag, color=a1.ORANGE, linewidth=1.9, label='LAG F-16 (JSBSim)')
            x.plot(t, y_np, color=a1.BLUE, linewidth=1.6, label=NP_NAME[c])
            if r == 0:
                x.legend(fontsize=8.5, frameon=False, labelcolor=a1.INK2, loc='upper left')
        dv = np.abs(a['speed'][:, i] - lag['speed'][:, i]).mean()
        ax[1, col].text(0.98, 0.04, f'평균 속도 차이 {dv:.0f} ft/s', transform=ax[1, col].transAxes,
                        ha='right', va='bottom', fontsize=9, color=a1.INK2)
        x = ax[3, col]
        a1.style(x, '두 기체의 위치 차이 (출발 조건 3개)', 'km')
        g = a1.gap_km(a, lag)
        for k, (v, alt) in enumerate(cf.CONDS):
            x.plot(t, g[:, k], color=[a1.INK2, a1.MUTED, a1.INK][k], linewidth=2.4 if k == i else 1.6,
                   linestyle=['-', (0, (4, 2)), (0, (1, 1.5))][k], label=f'조건 {k + 1}: {v:.0f} ft/s, {alt:.0f} ft 출발')
        x.text(0.02, 0.62, f'120초 시점 차이 {g[-1, 0]:.2f} / {g[-1, 1]:.2f} / {g[-1, 2]:.2f} km', transform=x.transAxes,
               ha='left', va='top', fontsize=8.5, color=a1.INK2)
        j = int(np.argmin(np.abs(t - 95)))
        x.annotate('조건 3: 180° 반전을 서로 반대 방향으로 선회', (t[j], g[j, 2]), xytext=(-210, 6),
                   textcoords='offset points', fontsize=8, color=a1.INK2,
                   arrowprops=dict(arrowstyle='-', color=a1.MUTED, linewidth=0.8))
        x.legend(fontsize=8, frameon=False, labelcolor=a1.INK2, loc='upper left')
        x.set_xlabel('시간 (초)', fontsize=9, color=a1.INK2)
    for r in range(4):
        lo = min(ax[r, c].get_ylim()[0] for c in range(2))
        hi = max(ax[r, c].get_ylim()[1] for c in range(2))
        for c in range(2):
            ax[r, c].set_ylim(lo, hi)
    v, alt = cf.CONDS[i]
    fig.suptitle(f'같은 F16FlightControl, 같은 목표 명령으로 LAG F-16(주황)과 함께 비행 '
                 f'(위 세 줄은 조건 {i + 1}: {v:.0f} ft/s, {alt:.0f} ft 출발)',
                 x=0.012, ha='left', fontsize=13, color=a1.INK, fontweight='bold')
    fig.text(0.012, 0.952, '0-5초 직진, 5-35초 최대 추력으로 최대 선회, 35-60초 20° 상승, 60-80초 20° 하강, 80초부터 180° 반전',
             fontsize=9.5, color=a1.INK2)
    fig.tight_layout(rect=(0, 0, 0.985, 0.945))
    fig.savefig(os.path.join(out, 'attempt1_before_after_v2.png'), dpi=130, facecolor=a1.SURFACE)


if __name__ == '__main__':
    main()
