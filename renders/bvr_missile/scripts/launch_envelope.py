"""
What the AIM-120C-class missile model can reach, with no aircraft model and no training.

1. Fly-out: speed over time after a level launch at Mach 0.9, at three altitudes.
2. Launch envelope: the longest launch range that still hits, for each direction the target is flying,
   once for a target that keeps flying straight and once for one that turns away at launch.
3. Two example shots against the turning target, one inside and one outside that range.

The target is a point that flies at constant speed and altitude (not the F-16 model): it can't lose speed
in a turn, dive, or climb. Launcher and target start at the same altitude; the launcher points at the target.

    python renders/bvr_missile/scripts/launch_envelope.py
Writes flyout.png, launch_envelope.png, example_shots.png and launch_envelope.txt next to this folder.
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
OUT = os.path.dirname(HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..', 'envs', 'models')))
from missile_model import MissileModel, AIM120C, isa_atmosphere, G  # noqa: E402

for f in ('Regular', 'Bold'):
    font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{f}.ttc')
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})  # the .ttc also holds Hangul

SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
BLUES = ['#86b6ef', '#2a78d6', '#0d366b']   # one hue, light to dark = low to high altitude
ORANGE = '#eb6834'

DEV = 'cuda:0' if torch.cuda.is_available() else 'cpu'
DT = 0.02
ALTS = [5000.0, 8000.0, 11000.0]            # m; the F-16 model is valid from 5,000 to 40,000 ft
SPEED = 250.0                               # m/s (820 ft/s) for launcher and target; the F-16 model is valid up to 900 ft/s
EVADE_G = 5.0
ft = lambda m: f"{m / 0.3048 / 1000:.0f}천 ft"


def style(ax, title, subtitle, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc='left', fontsize=12, color=INK, fontweight='bold', pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=INK2, va='bottom')
    ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(AXIS)


def simulate(alt, rng, aspect_deg, evade, record=None):
    """
    One missile per entry. alt, rng (m) and aspect_deg are tensors of the same length; aspect 0 = target flying
    straight at the launcher, 180 = straight away. evade: bool tensor, target turns away from the missile at EVADE_G.
    record: indices whose paths are kept. Returns the missile model, and the recorded paths.
    """
    n = len(rng)
    zero = torch.zeros(n, device=DEV)
    m = MissileModel(n, DEV, DT, AIM120C)
    m.launch(torch.ones(n, dtype=torch.bool, device=DEV), torch.stack((zero, zero, alt), -1),
             torch.stack((zero + SPEED, zero, zero), -1), zero, zero)
    tgt_pos = torch.stack((rng, zero, alt), -1)
    heading = math.pi - torch.deg2rad(aspect_deg)        # from north toward east
    turn_rate = G * math.sqrt(EVADE_G ** 2 - 1) / SPEED
    paths = []
    for k in range(int(AIM120C['t_max'] / DT) + 2):
        away = torch.atan2(tgt_pos[:, 1] - m.pos[:, 1], tgt_pos[:, 0] - m.pos[:, 0])   # heading that points away from the missile
        err = torch.atan2(torch.sin(away - heading), torch.cos(away - heading))
        heading = torch.where(evade, heading + err.clamp(-turn_rate * DT, turn_rate * DT), heading)
        tgt_vel = torch.stack((SPEED * torch.cos(heading), SPEED * torch.sin(heading), zero), -1)
        if record is not None and k % 25 == 0:
            paths.append((m.pos[record].cpu().clone(), tgt_pos[record].cpu().clone(), m.is_alive[record].cpu().clone()))
        m.step(tgt_pos, tgt_vel)
        tgt_pos = tgt_pos + DT * tgt_vel * m.is_alive[:, None]
        if not m.is_alive.any():
            break
    return m, paths


def flyout():
    alt = torch.tensor(ALTS, device=DEV)
    n = len(ALTS)
    zero = torch.zeros(n, device=DEV)
    m = MissileModel(n, DEV, DT, AIM120C)
    m.launch(torch.ones(n, dtype=torch.bool, device=DEV), torch.stack((zero, zero, alt), -1),
             torch.stack((0.9 * isa_atmosphere(alt)[1], zero, zero), -1), zero, zero)
    far = torch.stack((zero + 4e5, zero, alt), -1)
    t, mach, dist = [], [], []
    for k in range(int(AIM120C['t_max'] / DT)):
        m.step(far, torch.zeros(n, 3, device=DEV))
        t.append((k + 1) * DT)
        mach.append((m.vel.norm(dim=-1) / isa_atmosphere(m.pos[:, 2])[1]).cpu())
        dist.append(m.pos[:, 0].cpu() / 1000)
    mach, dist, alive_t = torch.stack(mach), torch.stack(dist), m.t.cpu()

    fig, ax = plt.subplots(figsize=(7.2, 4.2), facecolor=SURFACE)
    style(ax, '미사일 속도: 발사 후 시간에 따라', '마하 0.9로 수평 발사, 직진. 선 끝 = 마하 0.8 아래로 떨어져 소멸',
          '발사 후 시간 (초)', '마하수')
    lines = [f"{'altitude':>12s} {'peak Mach':>10s} {'flight time (s)':>16s} {'distance (km)':>14s}"]
    for i, a in enumerate(ALTS):
        k_end = int(alive_t[i] / DT) - 1
        ax.plot(t[:k_end], mach[:k_end, i], color=BLUES[i], linewidth=2)
        ax.text(t[k_end - 1] + 1, mach[k_end - 1, i], f"고도 {ft(a)}", fontsize=8.5, color=INK2, va='center')
        lines.append(f"{a:10.0f} m {mach[:, i].max():10.2f} {alive_t[i]:16.1f} {dist[k_end - 1, i]:14.1f}")
    ax.axvline(AIM120C['t_thrust'], color=AXIS, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(AIM120C['t_thrust'] + 1, 0.15, '모터 연소 종료 (8초)', fontsize=8.5, color=MUTED)
    ax.set_xlim(0, 135)
    ax.set_ylim(0, 4.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'flyout.png'), dpi=150)
    plt.close(fig)
    return lines


def envelope():
    aspects = list(range(0, 181, 15))
    ranges = [1000.0 * r for r in range(1, 121)]
    grid = torch.cartesian_prod(torch.tensor(ALTS), torch.tensor([0.0, 1.0]), torch.tensor(aspects, dtype=torch.float32),
                                torch.tensor(ranges)).to(DEV)
    m, _ = simulate(grid[:, 0], grid[:, 3], grid[:, 2], grid[:, 1] > 0.5)
    hit = (m.status == MissileModel.HIT).reshape(len(ALTS), 2, len(aspects), len(ranges)).cpu()
    km = torch.tensor(ranges) / 1000
    rmax = (hit * km).amax(dim=-1)                                   # longest range that hits
    gaps = (hit.sum(-1) != (rmax - (torch.where(hit, km, torch.tensor(1e9))).amin(-1) + 1)).sum().item()

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), facecolor=SURFACE, sharey=True)
    titles = (('표적이 직진할 때', '표적은 방향을 바꾸지 않고 계속 비행'),
              ('표적이 발사 순간부터 회피할 때', f'{EVADE_G:.0f} g로 선회해 미사일 반대 방향으로 도주'))
    for j, ax in enumerate(axes):
        style(ax, titles[j][0], titles[j][1], '발사 순간 표적의 비행 방향 (0° = 나를 향해 정면, 180° = 등지고 도주)',
              '명중하는 최대 발사 거리 (km)' if j == 0 else '')
        for i, a in enumerate(ALTS):
            ax.plot(aspects, rmax[i, j], color=BLUES[i], linewidth=2, marker='o', markersize=4)
            ax.text(183, rmax[i, j, -1], f"고도 {ft(a)}", fontsize=8.5, color=INK2, va='center')
        ax.set_xticks(range(0, 181, 30))
        ax.set_xlim(-5, 215)
        ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'launch_envelope.png'), dpi=150)
    plt.close(fig)

    lines = [f"range sweep 1-120 km in 1 km steps; aspects with a gap inside the hit ranges: {gaps}"]
    for j, name in enumerate(('target flies straight', f'target turns away at {EVADE_G:.0f} g')):
        lines += ['', f"longest launch range that hits (km), {name}", f"{'aspect (deg)':>14s}" + ''.join(f"{a:6d}" for a in aspects)]
        for i, a in enumerate(ALTS):
            lines.append(f"{a:12.0f} m" + ''.join(f"{r:6.0f}" for r in rmax[i, j]))
    return lines, rmax


def examples(rmax):
    edge = float(rmax[1, 1, 0])                 # 8 km altitude, turning target, head-on
    rng = torch.tensor([1000 * (edge - 8), 1000 * (edge + 8)], device=DEV)
    alt = torch.full((2,), ALTS[1], device=DEV)
    m, paths = simulate(alt, rng, torch.zeros(2, device=DEV), torch.ones(2, dtype=torch.bool, device=DEV), record=torch.arange(2))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), facecolor=SURFACE)
    lines = []
    for i, ax in enumerate(axes):
        mis = torch.stack([p[0][i] for p in paths if p[2][i]]) / 1000
        tgt = torch.stack([p[1][i] for p in paths if p[2][i]]) / 1000
        hit = int(m.status[i]) == MissileModel.HIT
        style(ax, f"{rng[i] / 1000:.0f} km에서 발사: {'명중' if hit else '빗나감'}",
              f"고도 {ft(ALTS[1])}, 정면으로 오던 표적이 {EVADE_G:.0f} g로 회피. 미사일 비행 {m.t[i]:.0f}초"
              + ('' if hit else f", 가장 가까웠던 거리 {m.min_dist[i] / 1000:.1f} km"),
              '동쪽 (km)', '북쪽 (km)')
        ax.plot(tgt[:, 1], tgt[:, 0], color=ORANGE, linewidth=2)
        ax.plot(mis[:, 1], mis[:, 0], color=BLUES[1], linewidth=2)
        ax.scatter([0, tgt[0, 1]], [0, tgt[0, 0]], s=40, color=[BLUES[1], ORANGE], zorder=3, edgecolor=SURFACE, linewidth=2)
        ax.scatter([mis[-1, 1]], [mis[-1, 0]], s=70, marker='X' if hit else 'x', color=INK, zorder=4)
        ax.text(mis[len(mis) // 2, 1] + 1.5, mis[len(mis) // 2, 0], '미사일', fontsize=8.5, color=INK2, va='center')
        ax.text(tgt[0, 1] + 1.5, tgt[0, 0], '표적 (발사 순간 위치)', fontsize=8.5, color=INK2, va='center')
        ax.text(1.5, 0, '발사 지점', fontsize=8.5, color=MUTED, va='center')
        ax.set_aspect('equal', adjustable='datalim')
        lines.append(f"example shot from {rng[i] / 1000:.0f} km: {'HIT' if hit else 'MISS'}, flight {m.t[i]:.1f} s"
                     + ('' if hit else f", closest approach {m.min_dist[i]:.0f} m, missile fell below Mach {AIM120C['mach_min']}"))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'example_shots.png'), dpi=150)
    plt.close(fig)
    return lines


if __name__ == '__main__':
    out = ['AIM-120C-class missile model (envs/models/missile_model.py), dt 0.02 s',
           f'launcher and target at {SPEED:.0f} m/s, same altitude', '', 'fly-out, level launch at Mach 0.9']
    out += flyout()
    env_lines, rmax = envelope()
    out += [''] + env_lines + [''] + examples(rmax)
    text = '\n'.join(out)
    print(text)
    with open(os.path.join(OUT, 'launch_envelope.txt'), 'w') as f:
        f.write(text + '\n')
