"""
Attempt 1 of the report (make NeuralPlane's own F-16 fly like LAG's), shown as a flight, not as fight outcomes.

The same classical flight controller (F16FlightControl) flies NeuralPlane's F-16 and LAG's JSBSim F-16 through
compare_flight.py's 'hard' script (120 s: 30 s of turning as hard as possible at full throttle, a 20 deg climb, a
20 deg dive, a 180 deg reversal), from three starts. NeuralPlane's F-16 is flown twice:
    before  nothing matched: NeuralPlane's own engine, no force corrections, leading-edge flap fixed
    after   attempt 1's matching as in the BVR configs: LAG's F100 engine, the gear-up force corrections, LAG's flap
and, for comparison, attempt 2: lag_f16 (the PyTorch port of LAG's JSBSim F-16, here on the CPU).
No training, no policy. Reuses compare_flight.py's fly() and targets() unchanged; its own output files are not touched.

    python renders/lag_transfer/scripts/attempt1_before_after.py [plot=<start index>] [replot]
    replot: redraw from the flights saved by the last run (attempt1_before_after.npz)
Writes renders/lag_transfer/attempt1_before_after.txt and attempt1_before_after.png.
"""
import importlib.util
import math
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.realpath(__file__))
PLOT = int(next((x.split('=')[1] for x in sys.argv[1:] if x.startswith('plot=')), 1))
REPLOT = 'replot' in sys.argv[1:]          # read before compare_flight's arguments replace sys.argv
sys.argv = [sys.argv[0], 'script=hard']                           # compare_flight reads its script from argv
spec = importlib.util.spec_from_file_location('compare_flight', os.path.join(HERE, 'compare_flight.py'))
cf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cf)
SURFACE, INK, INK2, MUTED, GRID, AXIS = cf.SURFACE, cf.INK, cf.INK2, cf.MUTED, cf.GRID, cf.AXIS
BLUE, ORANGE = '#2a78d6', '#eb6834'
CASES = {'before': dict(engine_model='nlplant', aero_correction=None, lef_schedule=None), 'after': {}, 'port': {}}
TITLE = {'before': '맞추기 전: NeuralPlane 원래 F-16', 'after': '시도 1: 엔진, 공력, 앞전 플랩을 LAG에 맞춘 F-16',
         'port': '시도 2: JSBSim을 옮긴 lag_f16'}
NP_NAME = {'before': 'NeuralPlane F-16', 'after': 'NeuralPlane F-16 (맞춤)', 'port': 'lag_f16'}
BRANCH = 2          # the 800 ft/s start: at the 180 deg reversal (80 s) the two aircraft turn opposite ways


def fly(kind, overrides, port=False):
    cf.OVERRIDES.clear()
    cf.OVERRIDES.update(overrides)
    original = cf.JSBSimF16Model
    if port:                                   # compare_flight builds the JSBSim aircraft; build the port in its place
        from models.lag_f16 import LAGF16Model
        cf.JSBSimF16Model = lambda cfg, n, dev: LAGF16Model(cfg, n, dev)
    try:
        d = cf.fly(kind)
    finally:
        cf.JSBSimF16Model = original
    return {k: v.numpy().astype(np.float64) for k, v in d.items()}


def gap_km(a, b):
    return np.hypot(a['n'] - b['n'], a['e'] - b['e']) * 0.3048 / 1000


def style(ax, title, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc='left', fontsize=10.5, color=INK, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(AXIS)


def main():
    out = os.path.dirname(HERE)
    cache = os.path.join(out, 'attempt1_before_after.npz')
    if REPLOT and os.path.exists(cache):
        z = np.load(cache)
        lag = {k[4:]: z[k] for k in z.files if k.startswith('lag_')}
        np_ = {case: {k[len(case) + 1:]: z[k] for k in z.files if k.startswith(case + '_')} for case in CASES}
    else:
        lag = fly('jsbsim', {})
        np_ = {case: fly('jsbsim', {}, port=True) if case == 'port' else fly('nlplant', ov) for case, ov in CASES.items()}
        np.savez(cache, **{f'lag_{k}': v for k, v in lag.items()},
                 **{f'{case}_{k}': v for case in CASES for k, v in np_[case].items()})
    lines = ["compare_flight 'hard' script, 120 s, same F16FlightControl on both aircraft",
             f"{'case':>7s} {'start':>18s} | {'position gap at end':>19s} {'largest':>8s} | {'alt diff at end':>15s} | {'mean |speed diff|':>17s}"]
    for case in CASES:
        a = np_[case]
        g = gap_km(a, lag)
        for i, (v, alt) in enumerate(cf.CONDS):
            lines.append(f"{case:>7s} {v:4.0f} ft/s {alt:6.0f} ft | {g[-1, i]:16.6f} km {g[:, i].max():9.6f} km | "
                         f"{a['alt'][-1, i] - lag['alt'][-1, i]:+12.0f} ft | {np.abs(a['speed'][:, i] - lag['speed'][:, i]).mean():12.0f} ft/s")
    lines.append(f"before = {CASES['before']}; after = the bvr_selfplay config (engine f100, aero_gear_up.json, lef lag); "
                 "port = lag_f16 on the CPU")
    lines.append('800 ft/s start, before and after: the 180 deg reversal at 80 s is flown to the left by LAG and to the right '
                 'by NeuralPlane (headings 17 deg apart when it is commanded), so the gap after 80 s is that choice, '
                 'not the model.')
    text = '\n'.join(lines)
    print(text)
    with open(os.path.join(out, 'attempt1_before_after.txt'), 'w') as f:
        f.write(text + '\n')

    i = PLOT
    t = lag['t'][:, i]
    fig, ax = plt.subplots(4, 3, figsize=(19, 13), facecolor=SURFACE, sharex=True)
    for c, case in enumerate(CASES):
        a = np_[case]
        # headings as continuous lines (the two models wrap differently: 540 deg and 180 deg are the same direction)
        h_np = np.degrees(np.unwrap(np.radians(a['heading'][:, i])))
        h_lag = np.degrees(np.unwrap(np.radians(lag['heading'][:, i])))
        h_lag += 360 * np.round((h_np[0] - h_lag[0]) / 360)
        for r, (title, unit, y_np, y_lag) in enumerate((
                ('방향', '도', h_np, h_lag),
                ('속도', 'ft/s', a['speed'][:, i], lag['speed'][:, i]),
                ('고도', 'ft', a['alt'][:, i], lag['alt'][:, i]))):
            x = ax[r, c]
            style(x, f'{TITLE[case]}\n{title}' if r == 0 else title, unit)
            x.plot(t, y_lag, color=ORANGE, linewidth=1.9, label='LAG F-16 (JSBSim)')
            x.plot(t, y_np, color=BLUE, linewidth=1.6, linestyle=(0, (5, 3)) if case == 'port' else '-',
                   label=NP_NAME[case])
            if r == 0:
                x.legend(fontsize=8.5, frameon=False, labelcolor=INK2, loc='upper left')
        x = ax[3, c]
        style(x, '두 기체의 위치 차이 (출발 조건 3개)', 'km')
        g = gap_km(a, lag)
        for k, (v, alt) in enumerate(cf.CONDS):
            x.plot(t, g[:, k], color=[INK2, MUTED, INK][k], linewidth=1.6 if k != i else 2.4,
                   linestyle=['-', (0, (4, 2)), (0, (1, 1.5))][k], label=f'{v:.0f} ft/s, {alt:.0f} ft 출발')
        if case == 'port':
            x.text(0.5, 0.5, f'세 조건 모두 최대 {g.max() * 1e3:.0f} m (선이 0에 붙어 있음)\n남은 m는 제어기가 g를 float32로 재는 잡음.\nfloat64로 재면 1 mm 이하 (attempt1_port_float64.txt)', transform=x.transAxes,
                   ha='center', va='center', fontsize=10, color=INK2)
        else:
            x.text(0.02, 0.62, f'120초 끝 차이 {g[-1, 0]:.2f} / {g[-1, 1]:.2f} / {g[-1, 2]:.2f} km', transform=x.transAxes,
                   ha='left', va='top', fontsize=8.5, color=INK2)
            j = int(np.argmin(np.abs(t - 95)))
            x.annotate('180도 반전을 서로 반대로 돎', (t[j], g[j, BRANCH]), xytext=(-150, 6), textcoords='offset points',
                       fontsize=8, color=INK2, arrowprops=dict(arrowstyle='-', color=MUTED, linewidth=0.8))
        x.legend(fontsize=8, frameon=False, labelcolor=INK2, loc='upper left')
        x.set_xlabel('시간 (초)', fontsize=9, color=INK2)
    for r in range(4):                                                 # same scale in every column
        lo = min(ax[r, c].get_ylim()[0] for c in range(3))
        hi = max(ax[r, c].get_ylim()[1] for c in range(3))
        for c in range(3):
            ax[r, c].set_ylim(lo, hi)
    v, alt = cf.CONDS[i]
    fig.suptitle(f'같은 제어기, 같은 한계 기동 명령을 LAG F-16(주황)과 함께 날리면 '
                 f'(위 세 줄은 {v:.0f} ft/s, {alt:.0f} ft 출발)',
                 x=0.012, ha='left', fontsize=13, color=INK, fontweight='bold')
    fig.text(0.012, 0.952, '0-5초 직진, 5-35초 최대 추력으로 최대 선회, 35-60초 20도 상승, 60-80초 20도 하강, 80초부터 180도 반전',
             fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 0.985, 0.945))
    fig.savefig(os.path.join(out, 'attempt1_before_after.png'), dpi=130, facecolor=SURFACE)


if __name__ == '__main__':
    main()
