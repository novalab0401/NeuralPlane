"""
What happens if a policy trained in NeuralPlane is put into LAG as it is?

The policy is the low-level control policy that flies the BVR targets (envs/models/F16/control_policy/
actor_final_lp_50.pt, the safe-envelope experiment's final_lp). It was trained only on NeuralPlane's own F-16
(nlplant, F16Model with realistic_actuators, engine and aerodynamics as in control_realistic_safe_ar10_lp), long before
any LAG matching. Here it flies the same targets, through the same BVREnv code (its 22 observations, command low-pass,
0.2 s decisions), on three aircraft:
    trained   NeuralPlane's F-16 exactly as the policy was trained on it
    lag       LAG's F-16 in JSBSim, set up as LAG sets it up (gear up, fbw-override, the command bridge)
    lag_f16   the GPU port of LAG's F-16 (envs/models/lag_f16.py), here on the CPU
Targets (heading, climb angle, speed), 100 s: hold, turn 90 deg, climb 10 deg, descend 10 deg, speed up 100 ft/s,
reverse 180 deg (the 'normal' script of compare_flight.py). Four starts; the first is the policy's training start.

    python renders/lag_transfer/scripts/policy_in_lag.py [plot=<start index>] [replot]
    replot: redraw from the flights saved by the last run (policy_in_lag.pt) instead of flying again
    show=trained,lag: draw only these aircraft (default all three); the png name then ends in _<names>, so the
    three-aircraft figures are kept
Writes renders/lag_transfer/policy_in_lag.txt (tracking and envelope numbers per start and aircraft) and
policy_in_lag.png (every signal for one start, targets dashed).
"""
import math
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, ROOT)
from envs.bvr_env import BVREnv, ned_velocity  # noqa: E402

for f in ('Regular', 'Bold'):
    font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{f}.ttc')
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})
SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'

CONDS = [(600.0, 20000.0), (600.0, 15000.0), (700.0, 25000.0), (800.0, 32000.0)]     # start speed ft/s, altitude ft
SECONDS = 100.0
KINDS = {
    # NeuralPlane's F-16 as the control policy was trained on it: no LAG matching at all
    'trained': dict(aircraft_model='nlplant', engine_model='nlplant', aero_correction=None, lef_schedule=None),
    'lag': dict(aircraft_model='jsbsim'),
    'lag_f16': dict(aircraft_model='lag_f16'),
}
NAME = {'trained': 'NeuralPlane F-16 (학습한 기체)', 'lag': 'LAG F-16 (JSBSim)', 'lag_f16': 'lag_f16 (LAG 포트)'}
STYLE = {'trained': dict(color='#2a78d6', linewidth=1.9), 'lag': dict(color='#eb6834', linewidth=1.9),
         'lag_f16': dict(color='#a3410f', linewidth=1.3, linestyle=(0, (4, 2.5)))}
PLOT = int(next((x.split('=')[1] for x in sys.argv[1:] if x.startswith('plot=')), 0))
SHOW = next((x.split('=')[1].split(',') for x in sys.argv[1:] if x.startswith('show=')), list(KINDS))


def targets(t, v0):
    """Heading (deg), climb angle (deg), speed (ft/s) at time t: compare_flight.py's 'normal' script."""
    heading = 0.0 if t < 10 else (90.0 if t < 75 else -90.0)
    climb = 10.0 if 30 <= t < 45 else (-10.0 if 45 <= t < 60 else 0.0)
    speed = min(v0 + 100.0, 850.0) if 60 <= t < 75 else v0
    return heading, climb, speed


def fly(kind):
    n = len(CONDS)
    env = BVREnv(num_envs=n // 2, config='bvr_selfplay', random_seed=0, device='cpu',
                 overrides=dict(KINDS[kind], controller='policy', opponent='self', missiles=[0, 0]))
    env.reset()
    s = torch.zeros((n, 12))
    s[:, 1] = torch.arange(n) * 50000 / 0.3048          # 50 km apart, east of each other (no missiles anyway)
    s[:, 2] = torch.tensor([a for _, a in CONDS])
    s[:, 6] = torch.tensor([v for v, _ in CONDS])
    u = torch.zeros((n, 5))
    u[:, 0] = 2000.0
    m = env.model
    if hasattr(m, 'set_state'):
        m.set_state(torch.ones(n, dtype=torch.bool), s, u)
    else:
        m.s, m.u, m.recent_s, m.recent_u = s.clone(), u.clone(), s.clone(), u.clone()
    v0 = s[:, 6].clone()
    keys = ('t', 'heading', 'climb', 'speed', 'alt', 'bank', 'alpha', 'beta', 'p', 'elevator', 'aileron', 'rudder',
            'thrust', 'g', 'alive', 'th', 'tc', 'tv')
    rec = {k: [] for k in keys}
    deg = lambda x: x * 180 / math.pi
    steps = round(SECONDS / 0.2)
    for k in range(steps):
        t = k * 0.2
        tg = [targets(t, float(v)) for v in v0]
        env.target_heading = torch.tensor([math.radians(h) for h, _, _ in tg])
        env.climb_cmd = torch.tensor([math.radians(c) for _, c, _ in tg])
        env.target_vt = torch.tensor([sp for _, _, sp in tg])
        with torch.no_grad():
            env._control_decision()
        st, uu = m.s.float(), m.u.float()
        ax, ay, az = m.get_acceleration()
        vel = ned_velocity(st)
        for key, value in (('t', torch.full((n,), t + 0.2)), ('heading', deg(st[:, 5])),
                           ('climb', deg(torch.asin((vel[:, 2] / st[:, 6].clamp(min=1.0)).clamp(-1, 1)))),
                           ('speed', st[:, 6]), ('alt', st[:, 2]), ('bank', deg(st[:, 3])), ('alpha', deg(st[:, 7])),
                           ('beta', deg(st[:, 8])), ('p', deg(st[:, 9])), ('elevator', uu[:, 1]), ('aileron', uu[:, 2]),
                           ('rudder', uu[:, 3]), ('thrust', uu[:, 0]),
                           ('g', torch.sqrt(ax ** 2 + ay ** 2 + az ** 2).float() / 32.174), ('alive', env.alive.float()),
                           ('th', torch.tensor([h for h, _, _ in tg])), ('tc', torch.tensor([c for _, c, _ in tg])),
                           ('tv', torch.tensor([sp for _, _, sp in tg]))):
            rec[key].append(value.detach().cpu().float().clone())
    out = {k: torch.stack(v) for k, v in rec.items()}
    # why each lost aircraft was lost: the first frame it is gone still holds the state that crossed a limit
    cfg, out['cause'] = env.config, []
    for i in range(n):
        gone = (out['alive'][:, i] < 0.5).nonzero()
        if not len(gone):
            out['cause'].append('')
            continue
        j = int(gone[0])
        mach = float(out['speed'][j, i]) * 0.3048 / 340.0
        why = [name for name, bad in (
            ('altitude', float(out['alt'][j, i]) < cfg.altitude_limit),
            (f"speed {float(out['speed'][j, i]):.0f} ft/s", mach >= cfg.max_velocity or mach <= cfg.min_velocity),
            (f"AoA {float(out['alpha'][j, i]):.1f} deg", not cfg.min_alpha <= float(out['alpha'][j, i]) <= cfg.max_alpha),
            (f"sideslip {float(out['beta'][j, i]):.1f} deg", not cfg.min_beta <= float(out['beta'][j, i]) <= cfg.max_beta),
            (f"acceleration {float(out['g'][j, i]):.1f} g", float(out['g'][j, i]) * 32.174 > cfg.acceleration_limit)) if bad]
        out['cause'].append(', '.join(why) or 'limit (not identified)')
    # a lost aircraft (out of the flight limits) stays frozen in the env; blank it from the loss on
    dead = out['alive'] < 0.5
    for key in keys[1:14]:
        out[key][dead] = float('nan')
    return out


def wrap(x):
    return (x + 180) % 360 - 180


def summary(d, i):
    """Tracking and envelope numbers of start i (NaN-safe: only while flying)."""
    t = d['t'][:, i]
    alive = d['alive'][:, i] > 0.5
    lost_at = float(t[~alive][0]) if (~alive).any() else None
    ok = alive & (t >= 5)
    nm = lambda x: float(x[ok].abs().mean()) if ok.any() else float('nan')
    mx = lambda x: float(x[ok].abs().max()) if ok.any() else float('nan')
    he = wrap(d['heading'][:, i] - d['th'][:, i])
    ce = d['climb'][:, i] - d['tc'][:, i]
    ve = d['speed'][:, i] - d['tv'][:, i]
    # how long the 90 deg turn takes to get within 5 deg, from the first decision flown with the new target
    cmd = d['th'][:, i] == 90.0
    turn = alive & cmd & (he.abs() <= 5)
    settle = float(t[turn][0] - t[cmd][0] + 0.2) if turn.any() else float('nan')
    # aileron direction reversals per 10 s: a measure of oscillation (the policy's command flipping back and forth)
    da = d['aileron'][1:, i] - d['aileron'][:-1, i]
    flips = ((torch.sign(da[1:]) * torch.sign(da[:-1])) < 0) & (da[1:].abs() > 0.2) & ok[2:]
    per10 = float(flips.sum()) / max(float(ok.sum()) * 0.2 / 10, 1e-9)
    return dict(lost=lost_at, cause=d['cause'][i], he=nm(he), ce=nm(ce), ve=nm(ve), settle=settle, beta=mx(d['beta'][:, i]),
                alpha=float(d['alpha'][:, i][ok].max()) if ok.any() else float('nan'), g=mx(d['g'][:, i]), flips=per10)


def unwrap_deg(y):
    """A heading as one continuous line: every 0.2 s step taken the short way round (NaN after a loss stays NaN)."""
    out = y.clone()
    ok = torch.isfinite(y).nonzero().squeeze(-1)
    if len(ok) > 1:
        v = y[ok]
        out[ok] = v[0] + torch.cat((torch.zeros(1), torch.cumsum(wrap(v[1:] - v[:-1]), 0)))
    return out


def heading_lines(data, i):
    """Continuous headings of every aircraft, and the target drawn next to them: each target segment is placed at the
    equivalent angle (+-360) nearest to where the aircraft are at the end of that segment."""
    lines = {kind: unwrap_deg(data[kind]['heading'][:, i]) for kind in KINDS}
    tgt = data['trained']['th'][:, i].clone()
    ends = torch.stack(list(lines.values()))                          # (kinds, T)
    seg_start = 0
    for k in range(1, len(tgt) + 1):
        if k == len(tgt) or tgt[k] != tgt[seg_start]:
            near = torch.nanmedian(ends[:, k - 1])
            tgt[seg_start:k] += 360 * torch.round((near - tgt[seg_start]) / 360)
            seg_start = k
    return lines, tgt


def panel(ax, title, ylabel, data, key, i, target=None, legend=False):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc='left', fontsize=10.5, color=INK, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(AXIS)
    t0 = data['trained']['t'][:, i]
    series = {kind: (data[kind]['t'][:, i], data[kind][key][:, i]) for kind in SHOW}
    tgt = data['trained'][target][:, i] if target is not None else None
    if key == 'heading':
        lines, tgt = heading_lines(data, i)
        series = {kind: (data[kind]['t'][:, i], lines[kind]) for kind in SHOW}
    if key == 'bank':
        # bank as how far the wings are from level (0 level, 90 knife-edge, 180 upside down): continuous through
        # inverted flight, where the signed angle jumps between +180 and -180; the turn direction is in the heading panel
        ax.axhspan(90, 185, color='#efeee9', zorder=0)
        ax.text(0.995, 0.97, '회색 = 뒤집힌 자세', transform=ax.transAxes, ha='right', va='top', fontsize=8, color=INK2)
        series = {kind: (series[kind][0], wrap(series[kind][1]).abs()) for kind in SHOW}
    if tgt is not None:
        ax.plot(t0, tgt, color=MUTED, linewidth=1.3, linestyle=(0, (4, 3)), label='목표')
    for kind in SHOW:
        tt, y = series[kind]
        ax.plot(tt, y, label=NAME[kind], **STYLE[kind])
        alive = data[kind]['alive'][:, i]
        lost = alive < 0.5
        if lost.any():
            j = int(lost.nonzero()[0])
            if j > 0:
                ax.plot(data[kind]['t'][j - 1, i], float(series[kind][1][j - 1]), marker='X', markersize=10,
                        color=STYLE[kind]['color'], linestyle='none')
    if key == 'heading':
        lo = min(float(np.nanmin(torch.stack([series[k][1] for k in SHOW]).numpy())), float(tgt.min()))
        hi = max(float(np.nanmax(torch.stack([series[k][1] for k in SHOW]).numpy())), float(tgt.max()))
        ticks = [v for v in range(-720, 721, 90) if lo - 45 <= v <= hi + 45]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f'{v}' if -180 < v <= 180 else f'{v} (={int(wrap(torch.tensor(float(v))))})' for v in ticks])
        ax.text(0.995, 0.03, '끊기지 않게 이어 그림: 270 = -90처럼 360도 차이는 같은 방향',
                transform=ax.transAxes, ha='right', va='bottom', fontsize=8, color=INK2)
    if key == 'bank':
        ax.set_ylim(0, 185)
        ax.set_yticks([0, 45, 90, 135, 180])
        ax.set_yticklabels(['0 수평', '45', '90 수직', '135', '180 뒤집힘'])
    if legend:
        ax.legend(fontsize=8.5, frameon=False, labelcolor=INK2, loc='upper left')


def main():
    cache = os.path.join(os.path.dirname(HERE), 'policy_in_lag.pt')
    if 'replot' in sys.argv[1:] and os.path.exists(cache):         # redraw from the last run's flights
        data = torch.load(cache)
    else:
        data = {kind: fly(kind) for kind in KINDS}
        torch.save(data, cache)
    causes = []
    lines = ['control policy actor_final_lp_50.pt (trained on NeuralPlane F-16 only), same targets on three aircraft',
             f"{'start':>17s} {'aircraft':>9s} | {'lost at':>8s} | {'|heading err|':>13s} {'|climb err|':>11s} "
             f"{'|speed err|':>11s} {'90deg turn':>10s} | {'max|beta|':>9s} {'max AoA':>8s} {'max g':>6s} {'ail flips/10s':>13s}"]
    for i, (v, alt) in enumerate(CONDS):
        for kind in KINDS:
            r = summary(data[kind], i)
            lost = f"{r['lost']:6.1f} s" if r['lost'] is not None else '      -'
            if r['cause']:
                causes.append(f"  {v:.0f} ft/s {alt:.0f} ft, {kind}: lost at {r['lost']:.1f} s, {r['cause']}")
            lines.append(f"{v:4.0f} ft/s {alt:5.0f} ft {kind:>9s} | {lost:>8s} | {r['he']:10.1f} deg {r['ce']:7.1f} deg "
                         f"{r['ve']:6.0f} ft/s {r['settle']:8.1f} s | {r['beta']:6.1f} deg {r['alpha']:5.1f} deg "
                         f"{r['g']:5.1f} {r['flips']:13.1f}")
        lines.append('')
    lines += ['errors are means over the flight from 5 s on, while flying; 90deg turn = time from the command (10 s) until',
              'the heading is within 5 deg; ail flips = aileron direction reversals larger than 0.2 deg per 10 s.']
    if causes:
        lines += ['', 'aircraft lost (crossed a flight limit of the BVR config):'] + causes
    text = '\n'.join(lines)
    print(text)
    out = os.path.dirname(HERE)
    with open(os.path.join(out, 'policy_in_lag.txt'), 'w') as f:
        f.write(text + '\n')

    i = PLOT
    fig, ax = plt.subplots(4, 2, figsize=(15, 13), facecolor=SURFACE, sharex=True)
    panel(ax[0, 0], '방향', '도', data, 'heading', i, 'th', legend=True)
    panel(ax[0, 1], '상승각', '도', data, 'climb', i, 'tc')
    panel(ax[1, 0], '속도', 'ft/s', data, 'speed', i, 'tv')
    panel(ax[1, 1], '고도', 'ft', data, 'alt', i)
    panel(ax[2, 0], '받음각', '도', data, 'alpha', i)
    panel(ax[2, 1], '옆미끄럼각', '도', data, 'beta', i)
    panel(ax[3, 0], '뱅크 크기 (날개가 수평에서 기운 정도, 좌우 무관)', '도', data, 'bank', i)
    panel(ax[3, 1], '에일러론 (조종면)', '도', data, 'aileron', i)
    for x in ax[3]:
        x.set_xlabel('시간 (초)', fontsize=9, color=INK2)
    v, alt = CONDS[i]
    fig.suptitle(f'NeuralPlane에서 학습한 제어 정책을 그대로 LAG에 넣으면 ({v:.0f} ft/s, {alt:.0f} ft 출발, 점선 = 목표, X = 비행 한계 이탈)',
                 x=0.012, ha='left', fontsize=13, color=INK, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    tag = '' if SHOW == list(KINDS) else '_' + '_'.join(SHOW)
    fig.savefig(os.path.join(out, f"policy_in_lag{'' if i == 0 else f'_start{i}'}{tag}.png"), dpi=130, facecolor=SURFACE)


if __name__ == '__main__':
    main()
