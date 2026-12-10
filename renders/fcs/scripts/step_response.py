"""
How the classical F-16 flight controller (envs/models/F16/F16_fcs.py) follows its commands, at three flight conditions.

Top row, inner layer alone (g and roll-rate commands, as a stick would give):
    g command 1 -> 4 -> 1, the angle of attack during it, and a roll-rate command of +60 then -60 deg/s.
Bottom row, with the autopilot on top (heading, climb angle and speed targets, as the BVR policy gives):
    heading +90 deg at 2 s, climb angle 0 -> 10 deg at 20 s, speed +100 ft/s at 30 s.
Every panel draws the command as a dashed grey line.

    python renders/fcs/scripts/step_response.py
Writes step_response.png and step_response.txt next to this folder.
"""
import math
import os
import sys
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'envs'))
from models.F16_model import F16Model  # noqa: E402
from models.F16.F16_fcs import F16FlightControl, DEFAULT_PARAMS  # noqa: E402
from utils.utils import parse_config  # noqa: E402

for f in ('Regular', 'Bold'):
    font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{f}.ttc')
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})  # the .ttc also holds Hangul
SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
BLUES = ['#86b6ef', '#2a78d6', '#0d366b']        # one hue, light to dark = slow and low to fast and high
DEV = 'cuda:0' if torch.cuda.is_available() else 'cpu'
CONDS = [(500.0, 12000.0), (650.0, 22000.0), (800.0, 32000.0)]      # speed (ft/s), altitude (ft)
LABEL = [f"{v:.0f} ft/s, {a / 1000:.0f}천 ft" for v, a in CONDS]
deg = lambda x: x * 180 / math.pi


def start(model):
    n = len(CONDS)
    s = torch.zeros((n, 12), device=DEV)
    s[:, 2] = torch.tensor([a for _, a in CONDS], device=DEV)
    s[:, 6] = torch.tensor([v for v, _ in CONDS], device=DEV)
    s[:, 4] = s[:, 7] = 0.05
    u = torch.zeros((n, 5), device=DEV)
    u[:, 0] = 5000.0
    model.s, model.u, model.recent_s, model.recent_u = s.clone(), u.clone(), s.clone(), u.clone()


def fly(seconds, command, autopilot):
    """command(t) -> the three commands at time t. Returns time and a dict of recorded signals, each (steps, 3)."""
    cfg = parse_config('bvr_selfplay')
    model = F16Model(cfg, len(CONDS), DEV, None)
    fcs = F16FlightControl(len(CONDS), DEV, model.dt)
    start(model)
    v0 = model.s[:, 6].clone()
    rec = {k: [] for k in ('nz', 'alpha', 'p', 'heading', 'climb', 'speed', 'bank')}
    t = []
    with torch.no_grad():
        for k in range(int(seconds / model.dt)):
            c = command(k * model.dt, v0)
            if autopilot:
                action = fcs.action(model, *c)
            else:
                throttle = (0.3 + 0.02 * (v0 - model.s[:, 6])).clamp(0, 1)      # hold the starting speed
                action = fcs.stick_action(model, c[0], c[1], throttle)
            model.update(action)
            s = model.s
            vel = fcs._velocity(s)
            t.append((k + 1) * model.dt)
            for key, value in (('nz', fcs.nz), ('alpha', deg(s[:, 7])), ('p', deg(s[:, 9])), ('heading', deg(s[:, 5])),
                               ('climb', deg(torch.asin(vel[:, 2] / s[:, 6]))), ('speed', s[:, 6]), ('bank', deg(s[:, 3]))):
                rec[key].append(value.cpu().clone())
    return torch.tensor(t), {k: torch.stack(v) for k, v in rec.items()}


def panel(ax, title, ylabel, t, lines, target, target_label='명령', xlabel='시간 (초)', labels=True):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc='left', fontsize=10.5, color=INK, fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(AXIS)
    if target is not None:
        ax.plot(t, target, color=MUTED, linewidth=1.4, linestyle=(0, (4, 3)), label=target_label)
    for i in range(lines.shape[1]):
        ax.plot(t, lines[:, i], color=BLUES[i], linewidth=1.8, label=LABEL[i] if labels else None)


def main():
    ones = lambda x: torch.full((len(CONDS),), float(x), device=DEV)
    g_cmd = lambda t: 4.0 if 3 <= t < 8 else 1.0
    p_cmd = lambda t: 60.0 if 12 <= t < 13 else (-60.0 if 13 <= t < 14 else 0.0)
    t1, a = fly(16, lambda t, v0: (ones(g_cmd(t)), ones(math.radians(p_cmd(t)))), autopilot=False)
    head = lambda t: 90.0 if t >= 2 else 0.0
    climb = lambda t: 10.0 if t >= 20 else 0.0
    t2, b = fly(45, lambda t, v0: (ones(math.radians(head(t))), ones(math.radians(climb(t))), v0 + (100.0 if t >= 30 else 0.0)), autopilot=True)

    fig, ax = plt.subplots(2, 3, figsize=(15, 8), facecolor=SURFACE)
    panel(ax[0, 0], '하중 (g): 명령 1 → 4 → 1', 'g', t1, a['nz'], torch.tensor([g_cmd(x) for x in t1.tolist()]))
    panel(ax[0, 1], '받음각 (같은 기동 중)', '도', t1, a['alpha'], torch.full_like(t1, DEFAULT_PARAMS['alpha_limit_deg']), '받음각 제한', labels=False)
    panel(ax[0, 2], '롤 속도: 명령 +60 → −60 도/초', '도/초', t1, a['p'], torch.tensor([p_cmd(x) for x in t1.tolist()]), labels=False)
    ax[0, 2].set_xlim(11, 16)
    panel(ax[1, 0], '방향: 2초에 목표 +90도', '도', t2, b['heading'], torch.tensor([head(x) for x in t2.tolist()]), '목표', labels=False)
    panel(ax[1, 1], '상승각: 20초에 목표 10도', '도', t2, b['climb'], torch.tensor([climb(x) for x in t2.tolist()]), '목표', labels=False)
    speed_error = b['speed'] - torch.tensor([v for v, _ in CONDS])
    panel(ax[1, 2], '속도: 30초에 목표 +100 ft/s (시작 속도와의 차이)', 'ft/s', t2, speed_error,
          torch.tensor([100.0 if x >= 30 else 0.0 for x in t2.tolist()]), '목표', labels=False)
    ax[0, 0].legend(fontsize=8.5, frameon=False, labelcolor=INK2, loc='upper right')
    ax[0, 1].legend(fontsize=8.5, frameon=False, labelcolor=INK2, loc='upper right')
    fig.suptitle('F-16 비행제어기 계단 응답: 위 = 내부 층(g·롤 속도 명령), 아래 = 자동조종(방향·상승각·속도 목표)',
                 x=0.012, ha='left', fontsize=13, color=INK, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(os.path.dirname(HERE), 'step_response.png'), dpi=140, facecolor=SURFACE)

    dt = float(t1[1] - t1[0])
    sl = lambda t, x, y: slice(int(x / dt), int(y / dt))
    lines = ['flight condition          | g step 1->4: time to 3.7 g, peak, mean over the last 1.5 s, max AoA | roll 60 deg/s: time to 54, peak'
             ' | heading +90: time to within 5 deg, overshoot | level-flight climb angle 12-20 s: mean, std | climb 10 deg: mean 35-45 s | speed +100: reached at 45 s']
    for i, (v, alt) in enumerate(CONDS):
        nz, p = a['nz'][:, i], a['p'][:, i]
        seg, roll = nz[sl(t1, 3, 8)], p[sl(t1, 12, 13)]
        t90 = float((seg >= 3.7).float().argmax()) * dt if (seg >= 3.7).any() else float('nan')
        r90 = float((roll >= 54).float().argmax()) * dt if (roll >= 54).any() else float('nan')
        h = b['heading'][:, i]
        inside = (h - 90).abs() < 5
        th = float(inside.float().argmax()) * dt - 2 if inside.any() else float('nan')
        c = b['climb'][:, i]
        lines.append(f"{v:4.0f} ft/s at {alt:6.0f} ft | {t90:5.2f} s, {seg.max():5.2f} g, {nz[sl(t1, 6.5, 8)].mean():5.2f} g, {a['alpha'][sl(t1, 3, 8), i].max():5.1f} deg"
                     f" | {r90:5.2f} s, {roll.max():5.1f} deg/s | {th:5.1f} s, {h.max() - 90:5.1f} deg"
                     f" | {c[sl(t2, 12, 20)].mean():+5.2f}, {c[sl(t2, 12, 20)].std():4.2f} deg | {c[sl(t2, 35, 45)].mean():5.2f} deg | {speed_error[-1, i]:5.1f} ft/s")
    text = '\n'.join(lines)
    print(text)
    with open(os.path.join(os.path.dirname(HERE), 'step_response.txt'), 'w') as f:
        f.write(text + '\n')


if __name__ == '__main__':
    main()
