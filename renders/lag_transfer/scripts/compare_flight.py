"""
Does the same flight controller fly the same way on NeuralPlane's F-16 and on LAG's JSBSim F-16? No training involved.

Both aircraft start from the same state and get the same heading / climb-angle / speed targets over 100 s, the kind
of manoeuvres the BVR policy asks for: hold, turn 90 deg, climb 10 deg, descend 10 deg, speed up, reverse 180 deg.
F16FlightControl flies both (envs/models/F16/F16_fcs.py); the JSBSim one is set up as LAG sets it up
(envs/models/jsbsim_f16_model.py).

    python renders/lag_transfer/scripts/compare_flight.py [key=value ...]
    key=value pairs are config overrides for both aircraft, e.g. gear_down=false
Writes compare_flight.png (one condition, every signal, both aircraft, the target dashed) and compare_flight.txt
(how far apart the two are, for every condition).
"""
import math
import os
import sys
import torch
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'envs'))
from models.F16_model import F16Model  # noqa: E402
from models.jsbsim_f16_model import JSBSimF16Model  # noqa: E402
from models.F16.F16_fcs import F16FlightControl  # noqa: E402
from utils.utils import parse_config  # noqa: E402

for f in ('Regular', 'Bold'):
    font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{f}.ttc')
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})  # the .ttc also holds Hangul
SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
COLOR = {'nlplant': '#2a78d6', 'jsbsim': '#eb6834'}
NAME = {'nlplant': 'NeuralPlane F-16', 'jsbsim': 'LAG F-16 (JSBSim)'}

CONDS = [(600.0, 15000.0), (700.0, 25000.0), (800.0, 32000.0)]     # start speed (ft/s), altitude (ft)
PLOT_COND = int(OVERRIDES_PLOT) if (OVERRIDES_PLOT := next((x.split("=")[1] for x in sys.argv[1:] if x.startswith("plot=")), None)) else 1
SECONDS = 120.0 if ('script=hard' in sys.argv or 'script=random' in sys.argv) else 100.0
OVERRIDES = {k: yaml.safe_load(v) for k, v in (x.split('=', 1) for x in sys.argv[1:] if '=' in x and not x.startswith('plot='))}


SCRIPT = OVERRIDES.pop('script', 'normal')


_RANDOM = {}


def _random_command(second, v0):
    """random: like the BVR random pilot, a new choice every second (same sequence on both aircraft): heading change
    from the BVR option list, climb angle from it, speed from it."""
    if second not in _RANDOM:
        g = torch.Generator().manual_seed(1000 + second)
        _RANDOM[second] = (float([0, 30, -30, 60, -60, 90, -90, 135, -135, 180][int(torch.randint(0, 10, (1,), generator=g))]),
                           float([-20, -10, 0, 10, 20][int(torch.randint(0, 5, (1,), generator=g))]),
                           float([600, 700, 800][int(torch.randint(0, 3, (1,), generator=g))]))
    return _RANDOM[second]


def targets(t, v0, heading_now=0.0):
    if SCRIPT == 'random':
        if t < 5:
            return 0.0, 0.0, v0
        dh, climb, speed = _random_command(int(t), v0)
        key = (int(t), round(v0))
        if key not in targets.held:
            targets.held[key] = heading_now + dh                # heading change measured from where the aircraft points
        return targets.held[key], climb, speed
    """Heading (deg, from the start heading), climb angle (deg) and speed (ft/s) to hold at time t.
    normal: hold, turn 90, climb 10, descend 10, speed up 100, reverse 180.
    hard (energy-limited): 30 s of turning as hard as possible at full throttle, a 20 deg climb at full throttle,
    a 20 deg dive, then a 180 deg reversal at the start speed."""
    if SCRIPT == 'hard':
        if t < 5:
            return 0.0, 0.0, v0
        if t < 35:
            return heading_now + 170.0, 0.0, 900.0          # always 170 deg to go: maximum bank, AoA limit
        if t < 60:
            return 0.0, 20.0, 900.0
        if t < 80:
            return 0.0, -20.0, 900.0
        return 180.0, 0.0, v0
    heading = 0.0 if t < 10 else (90.0 if t < 75 else -90.0)
    climb = 10.0 if 30 <= t < 45 else (-10.0 if 45 <= t < 60 else 0.0)
    speed = min(v0 + 100.0, 850.0) if 60 <= t < 75 else v0
    return heading, climb, speed


def fly(kind):
    targets.held = {}            # random script: heading targets are set from each aircraft's own heading
    cfg = parse_config('bvr_selfplay')
    for key, value in OVERRIDES.items():
        setattr(cfg, key, value)
    n = len(CONDS)
    model = JSBSimF16Model(cfg, n, 'cpu') if kind == 'jsbsim' else F16Model(cfg, n, 'cpu', None)
    s = torch.zeros((n, 12))
    s[:, 2] = torch.tensor([a for _, a in CONDS])
    s[:, 6] = torch.tensor([v for v, _ in CONDS])
    u = torch.zeros((n, 5))
    u[:, 0] = 2000.0
    if kind == 'jsbsim':
        model.set_state(torch.ones(n, dtype=torch.bool), s, u)
    else:
        model.s, model.u, model.recent_s, model.recent_u = s.clone(), u.clone(), s.clone(), u.clone()
    fcs = F16FlightControl(n, 'cpu', model.dt)
    v0 = s[:, 6].clone()
    rec = {k: [] for k in ('t', 'heading', 'climb', 'speed', 'alt', 'bank', 'nz', 'alpha', 'thrust', 'n', 'e')}
    every = round(0.1 / model.dt)
    deg = lambda x: x * 180 / math.pi
    for k in range(round(SECONDS / model.dt)):
        t = k * model.dt
        tg = [targets(t, float(v), math.degrees(float(h))) for v, h in zip(v0, model.s[:, 5])]
        heading = torch.tensor([math.radians(h) for h, _, _ in tg])
        climb = torch.tensor([math.radians(c) for _, c, _ in tg])
        speed = torch.tensor([sp for _, _, sp in tg])
        with torch.no_grad():
            model.update(fcs.action(model, heading, climb, speed))
        if (k + 1) % every == 0:
            st = model.s
            vel = fcs._velocity(st)
            rec['t'].append(torch.full((n,), (k + 1) * model.dt))
            for key, value in (('heading', deg(st[:, 5])), ('climb', deg(torch.asin(vel[:, 2] / st[:, 6]))), ('speed', st[:, 6]),
                               ('alt', st[:, 2]), ('bank', deg(st[:, 3])), ('nz', fcs.nz), ('alpha', deg(st[:, 7])),
                               ('thrust', model.u[:, 0]), ('n', st[:, 0]), ('e', st[:, 1])):
                rec[key].append(value.clone())
    return {k: torch.stack(v) for k, v in rec.items()}


def panel(ax, title, ylabel, data, key, i, target=None, show_legend=False):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc='left', fontsize=10.5, color=INK, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(AXIS)
    t = data['nlplant']['t'][:, i]
    if target is not None:
        ax.plot(t, target, color=MUTED, linewidth=1.4, linestyle=(0, (4, 3)), label='목표')
    for kind in ('nlplant', 'jsbsim'):
        ax.plot(data[kind]['t'][:, i], data[kind][key][:, i], color=COLOR[kind], linewidth=1.8, label=NAME[kind])
    if show_legend:
        ax.legend(fontsize=8.5, frameon=False, labelcolor=INK2, loc='best')


def main():
    data = {kind: fly(kind) for kind in ('nlplant', 'jsbsim')}
    a, b = data['nlplant'], data['jsbsim']
    wrap = lambda x: (x + 180) % 360 - 180
    lines = [f"script {SCRIPT}; config overrides: {OVERRIDES or 'none'}",
             f'mean |NeuralPlane - LAG| over the {SECONDS:.0f} s, and at the end',
             f"{'start':>18s} | {'heading':>8s} {'climb':>7s} {'speed':>9s} {'altitude':>10s} {'g':>6s} {'AoA':>6s} | "
             f"{'alt diff at end':>15s} {'speed diff at end':>17s} {'position diff at end':>20s}"]
    for i, (v, alt) in enumerate(CONDS):
        d = lambda key: (a[key][:, i] - b[key][:, i]).abs().mean()
        dh = wrap(a['heading'][:, i] - b['heading'][:, i]).abs().mean()
        pos = math.hypot(float(a['n'][-1, i] - b['n'][-1, i]), float(a['e'][-1, i] - b['e'][-1, i])) * 0.3048 / 1000
        lines.append(f"{v:4.0f} ft/s {alt:6.0f} ft | {dh:6.1f} d {d('climb'):5.1f} d {d('speed'):5.0f} f/s {d('alt'):7.0f} ft {d('nz'):5.2f} {d('alpha'):5.1f}d | "
                     f"{float(a['alt'][-1, i] - b['alt'][-1, i]):+12.0f} ft {float(a['speed'][-1, i] - b['speed'][-1, i]):+13.0f} ft/s {pos:17.2f} km")
    lines.append('signs: + = NeuralPlane higher. d = deg, f/s = ft/s.')
    text = '\n'.join(lines)
    print(text)
    out = os.path.dirname(HERE)
    suffix = ('' if SCRIPT == 'normal' else '_' + SCRIPT) + ''.join(f'_{k}-{os.path.splitext(os.path.basename(str(v)))[0]}' for k, v in OVERRIDES.items())
    with open(os.path.join(out, f'compare_flight{suffix}.txt'), 'w') as f:
        f.write(text + '\n')

    i = PLOT_COND
    v0 = CONDS[i][0]
    t = a['t'][:, i].tolist()
    tg = [targets(x, v0, h) for x, h in zip(t, a['heading'][:, i].tolist())]
    fig, ax = plt.subplots(3, 2, figsize=(14, 10), facecolor=SURFACE, sharex=True)
    panel(ax[0, 0], '방향', '도', data, 'heading', i, torch.tensor([h for h, _, _ in tg]), show_legend=True)
    panel(ax[0, 1], '상승각', '도', data, 'climb', i, torch.tensor([c for _, c, _ in tg]))
    panel(ax[1, 0], '속도', 'ft/s', data, 'speed', i, torch.tensor([s for _, _, s in tg]))
    panel(ax[1, 1], '고도', 'ft', data, 'alt', i)
    panel(ax[2, 0], '하중 (g)', 'g', data, 'nz', i)
    panel(ax[2, 1], '추력', 'lb', data, 'thrust', i)
    for x in ax[2]:
        x.set_xlabel('시간 (초)', fontsize=9, color=INK2)
    fig.suptitle(f'같은 제어기, 같은 명령: NeuralPlane F-16 vs LAG F-16 ({CONDS[i][0]:.0f} ft/s, {CONDS[i][1]:.0f} ft에서 출발)',
                 x=0.012, ha='left', fontsize=13, color=INK, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(out, f'compare_flight{suffix}.png'), dpi=140, facecolor=SURFACE)


if __name__ == '__main__':
    main()
