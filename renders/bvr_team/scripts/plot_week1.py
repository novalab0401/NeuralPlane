"""
Figures for week 1 of the 2v2 plan (2026-12-17): what BVRTeamEnv looks like, the step-1 check (team_size 1 = BVREnv)
before and after the 12-17 fix, and the step-4 check (datalink track sharing). No missiles are launched in any of these
runs; they show the aircraft, radars and datalink only.

    python renders/bvr_team/scripts/plot_week1.py
Writes renders/bvr_team/figures/week1_{1_env,2_equivalence,3_link}.png and week1_data.pt.
"""
import math
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'envs'))
from bvr_env import BVREnv, FT  # noqa: E402
from bvr_team_env import BVRTeamEnv  # noqa: E402

OUT = os.path.join(HERE, '..', 'figures')
DEV = 'cuda:0'
RED, BLUE = '#ec4647', '#257de0'                       # reference palette slots 8 and 1; BLUE = ours, RED = enemy
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
from matplotlib import font_manager
for _f in ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'):
    if os.path.exists(_f):
        font_manager.fontManager.addfont(_f)
_FAMILY = font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
plt.rcParams.update({'font.family': _FAMILY, 'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.titleweight': 'bold'})


def frame(pos, fights, A, k, ref=None):
    """Positions (km) in each fight's own frame: our (blue) flight's centre at the start at 0, red's on +x. ref = (centre,
    angle) of the start, so later positions are drawn in the same fixed frame; returned with the points when None."""
    p = pos.reshape(fights, A, 3)[..., :2] / 1000.0                       # (f, A, [north, east]) km
    if ref is None:
        our_c, enemy_c = p[:, :k].mean(1), p[:, k:].mean(1)
        ax = enemy_c - our_c
        ref = (our_c, torch.atan2(ax[:, 1], ax[:, 0]))                  # angle from north toward east
    our_c, ang = ref
    rel = p - our_c[:, None]
    # rotate so the axis points east (x): x = component along the axis, y = to its left (north when axis is east)
    x = rel[..., 0] * torch.cos(ang)[:, None] + rel[..., 1] * torch.sin(ang)[:, None]
    y = -rel[..., 0] * torch.sin(ang)[:, None] + rel[..., 1] * torch.cos(ang)[:, None]
    return torch.stack((x, -y), -1), ref


# ---------------------------------------------------------------- figure 1: the 2v2 env
def fig_env():
    env = BVRTeamEnv(300, 'bvr_team', random_seed=4, device=DEV, overrides=dict(opponent='self', obs_noise_std=0.0))
    env.reset()
    start = frame(env._pos_si(), env.num_envs, env.A, env.k)[0].cpu().numpy()       # (f, 4, 2)
    lat = np.linalg.norm(start[:, 0] - start[:, 1], axis=-1)
    gap = np.linalg.norm(start[:, :2].mean(1) - start[:, 2:].mean(1), axis=-1)

    # one fight flown 150 s, nobody launches: everyone flies at the nearest enemy it knows of, except our (blue) lead,
    # which turns 90 deg off its target from 40 s to 100 s (so its own radar loses the reds)
    ex = BVRTeamEnv(1, 'bvr_team', random_seed=4, device=DEV, overrides=dict(opponent='self', obs_noise_std=0.0))
    ex.reset()
    H = ex.config.heading_offsets_deg.index
    path, own, shared = [], [], []
    p0, ref = frame(ex._pos_si(), 1, ex.A, ex.k)
    path.append(p0[0].cpu().numpy())
    for i in range(150):
        a = ex.scripted_action()
        a[:, 3] = 0
        if 40 <= i < 100:
            a[0, 0] = H(-90)
        ex.step(a)
        path.append(frame(ex._pos_si(), 1, ex.A, ex.k, ref)[0][0].cpu().numpy())
        own.append(ex.lock[0].cpu().numpy())
        shared.append((ex.track[0] & ~ex.lock[0]).cpu().numpy())
    path, own, shared = np.array(path), np.array(own), np.array(shared)          # path[0] = start, path[i] = after i s

    fig = plt.figure(figsize=(13, 7.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.85], width_ratios=[1, 1.35], hspace=0.45, wspace=0.18)
    fig.suptitle('2v2 환경: 시작 배치, 비행, 레이더·링크로 누가 누구를 보는가', x=0.01, ha='left', fontsize=14, fontweight='bold')

    a0 = fig.add_subplot(gs[0, 0])
    a0.scatter(start[:, :2, 0].ravel(), start[:, :2, 1].ravel(), s=9, color=BLUE, alpha=0.5, linewidths=0, label='파랑 편대 (우리)')
    a0.scatter(start[:, 2:, 0].ravel(), start[:, 2:, 1].ravel(), s=9, color=RED, alpha=0.5, linewidths=0, label='빨강 편대 (적)')
    a0.set_aspect('equal')
    a0.set_xlabel('두 편대를 잇는 축 방향 (km)')
    a0.set_ylabel('축에 수직 (km)')
    a0.set_title('(가) 시작 위치, 교전 300개 겹쳐 그림', loc='left')
    a0.legend(loc='upper center', frameon=False, ncol=2)
    a0.text(0.02, 0.04, f'편대 중심 사이 {gap.min():.0f}–{gap.max():.0f} km\n편대 간격 {lat.min():.1f}–{lat.max():.1f} km',
            transform=a0.transAxes, color=INK, fontsize=9)
    a0.set_ylim(-14, 14)

    a1 = fig.add_subplot(gs[0, 1])
    for j, (c, name) in enumerate([(BLUE, '파랑 장기'), (BLUE, '파랑 윙맨'), (RED, '빨강 1'), (RED, '빨강 2')]):
        ls = '-' if j % 2 == 0 else '--'
        a1.plot(path[:, j, 0], path[:, j, 1], color=c, lw=2, ls=ls)
        a1.plot(*path[0, j], 'o', color=c, ms=8, mec='white', mew=2)
        a1.annotate(name, path[-1, j], xytext=(6, -10) if j == 0 else (6, 0), textcoords='offset points', color=INK,
                    fontsize=9, va='center')
    t40, t100 = 40, 100
    a1.plot(*path[t40, 0], 'D', color=INK, ms=7, mec='white', mew=1.5)
    a1.annotate('40초: 장기가 표적에서 90° 돌아섬', path[t40, 0], xytext=(8, 12), textcoords='offset points', fontsize=9, color=INK)
    a1.plot(*path[t100, 0], 'D', color=INK, ms=7, mec='white', mew=1.5)
    a1.annotate('100초: 다시 표적 쪽으로', path[t100, 0], xytext=(10, 10), textcoords='offset points', fontsize=9, color=INK, ha='left')
    a1.set_aspect('equal')
    a1.set_ylim(-6, 21)
    a1.set_xlabel('두 편대를 잇는 축 방향 (km)')
    a1.set_ylabel('축에 수직 (km)')
    a1.set_title('(나) 한 교전, 150초 (아무도 쏘지 않음; ●=출발, 실선=장기·1번, 점선=윙맨·2번)', loc='left')

    a2 = fig.add_subplot(gs[1, :])
    t = np.arange(1, len(own) + 1)
    states = np.where(own, 2, np.where(shared, 1, 0))                     # 2 own radar, 1 wingman's track only, 0 none
    colors = {2: '#3d3d3d', 1: '#9c9c9c', 0: '#f2f2f2'}
    for row, j in enumerate((0, 1)):
        for v in (2, 1, 0):
            m = states[:, j] == v
            a2.bar(t[m], 0.8, bottom=1 - row, width=1.0, color=colors[v], align='center', linewidth=0)
    a2.set_yticks([1.4, 0.4])
    a2.set_yticklabels(['빨강 1을', '빨강 2를'])
    a2.set_xlim(0, len(own) + 1)
    a2.set_ylim(-0.1, 1.9)
    a2.grid(False)
    for xv in (40.5, 100.5):
        a2.axvline(xv, color=BLUE, lw=1.5, ls='--', zorder=3)
    a2.annotate('', xy=(100.5, 1.86), xytext=(40.5, 1.86), arrowprops=dict(arrowstyle='<->', color=BLUE, lw=1.2))
    a2.text(70.5, 1.9, '장기가 표적에서 90° 돌아선 구간 (40–100초)', ha='center', va='bottom', fontsize=9, color=INK)
    a2.set_ylim(-0.1, 2.15)
    a2.set_xlabel('교전 시간 (초)')
    a2.set_title('(다) 파랑 장기가 각 빨강 기체를 어떻게 알고 있나', loc='left')
    from matplotlib.patches import Patch
    a2.legend(handles=[Patch(color=colors[2], label='내 레이더로 봄'), Patch(color=colors[1], label='윙맨 트랙을 링크로 받아서 봄'),
                       Patch(facecolor=colors[0], edgecolor=INK2, label='트랙 없음 (마지막 위치로 추정)')],
              loc='upper center', bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False)
    fig.savefig(os.path.join(OUT, 'week1_1_env.png'), dpi=150, bbox_inches='tight', facecolor='white')
    return dict(start=start, path=path, own=own, shared=shared)


# ---------------------------------------------------------------- figure 2: team_size 1 = BVREnv
class TeamEnvBeforeFix(BVRTeamEnv):
    """BVRTeamEnv as it was before the 12-17 fix: with enemy_info full, a lost enemy's estimate kept being moved on."""

    def _update_sensors(self, pos, elapsed=0.0):
        s, E = self.model.s, self.enemies
        nose = torch.stack((torch.cos(s[:, 4]) * torch.cos(s[:, 5]), torch.cos(s[:, 4]) * torch.sin(s[:, 5]), torch.sin(s[:, 4])), -1)
        rel = pos[E] - pos[:, None]
        dist = rel.norm(dim=-1).clamp(min=1.0)
        self.lock = (self.alive[:, None] & self.alive[E] & (dist <= self.lock_range)
                     & ((rel * nose[:, None]).sum(-1) / dist >= self.lock_cos))
        self.track = self.lock
        seen = (self.track if self.enemy_info == 'tracks' else torch.ones_like(self.track)) & self.alive[E]   # the old line
        vel = self._vel_si()
        self.est_pos = torch.where(seen[..., None], pos[E], self.est_pos)
        self.est_vel = torch.where(seen[..., None], vel[E], self.est_vel)
        self.est_age = torch.where(seen, torch.zeros_like(self.est_age), self.est_age + elapsed)


def fig_equivalence(fights=64, steps=150):
    saved = os.path.join(OUT, 'week1_data.pt')
    if os.path.exists(saved) and 'rows' in torch.load(saved, weights_only=False) and '--rerun' not in sys.argv:
        return plot_equivalence(torch.load(saved, weights_only=False)['rows'], steps)
    ovr = dict(team_size=1, init_range_km=[30, 60], max_time=300, opponent='self', enemy_info='full', radar=True,
               missiles=[4, 4], obs_noise_std=0.0)
    ref = BVREnv(fights, 'bvr_team', random_seed=3, device=DEV, overrides=ovr)
    old = TeamEnvBeforeFix(fights, 'bvr_team', random_seed=3, device=DEV, overrides=ovr)
    new = BVRTeamEnv(fights, 'bvr_team', random_seed=3, device=DEV, overrides=ovr)
    for e in (ref, old, new):
        e.reset()
    g = torch.Generator().manual_seed(11)
    rows = []
    for i in range(steps):
        act = torch.stack([torch.randint(0, int(v), (ref.n,), generator=g) for v in ref.action_space.nvec], -1)
        act[:, 3] = (torch.rand(ref.n, generator=g) < 0.15).long()          # the same random actions as check_1v1_equivalence
        act = act.to(DEV)
        ref.step(act)
        old.step(torch.cat((act, torch.zeros_like(act[:, :1])), -1))
        new.step(torch.cat((act, torch.zeros_like(act[:, :1])), -1))
        d_old = (ref.model.s - old.model.s).abs().view(fights, -1).amax(1)
        d_new = (ref.model.s - new.model.s).abs().view(fights, -1).amax(1)
        rows.append((d_old.max().item(), int((d_old > 0).sum()), d_new.max().item(), int((d_new > 0).sum())))
    return plot_equivalence(np.array(rows), steps)


def plot_equivalence(r, steps):
    t = np.arange(1, steps + 1)

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, 4.6))
    fig.suptitle('1단계 검증: 팀 크기 1인 새 환경은 기존 1v1과 똑같이 나는가 (교전 64개, 같은 무작위 행동)',
                 x=0.01, ha='left', fontsize=13, fontweight='bold')
    pos = r[:, 0] > 0
    a0.semilogy(t[pos], r[pos, 0], color=INK2, lw=2)
    first = int(t[pos][0]) if pos.any() else None
    if first:
        a0.plot(first, r[first - 1, 0], 'o', color=INK, ms=8, mec='white', mew=2)
        a0.annotate(f'{first}초: 첫 차이 {r[first - 1, 0]:.3g}\n(상대가 이미 격추된 교전)', (first, r[first - 1, 0]),
                    xytext=(14, 6), textcoords='offset points', fontsize=9, color=INK)
    a0.set_xlim(0, steps)
    a0.set_xlabel('교전 시간 (초)')
    a0.set_ylabel('가장 큰 상태 차이 (로그 눈금)')
    a0.set_title('(가) 수정 전: 갈라진 정도', loc='left')
    a0.text(0.98, 0.45, f'수정 후: {steps}초 동안 모든 결정에서 정확히 0' if r[:, 2].max() == 0 else '수정 후에도 차이 있음',
            transform=a0.transAxes, ha='right', va='bottom', fontsize=10, color=INK, fontweight='bold')

    a1.step(t, r[:, 1], where='post', color=INK2, lw=2, label='수정 전')
    a1.step(t, r[:, 3], where='post', color=INK, lw=2, ls='--', label='수정 후')
    a1.set_xlim(0, steps)
    a1.set_ylim(-0.5, max(r[:, 1].max(), 1) + 1)
    a1.set_xlabel('교전 시간 (초)')
    a1.set_ylabel('기존 1v1과 다른 교전 수 (64개 중)')
    a1.set_title('(나) 갈라진 교전 수', loc='left')
    a1.legend(frameon=False, loc='upper left')
    fig.savefig(os.path.join(OUT, 'week1_2_equivalence.png'), dpi=150, bbox_inches='tight', facecolor='white')
    return dict(rows=r)


# ---------------------------------------------------------------- figure 3: the datalink check
def fig_link():
    txt = open(os.path.join(HERE, '..', 'results', 'check_link.txt')).read()
    import re
    vals = [float(x) for x in re.findall(r'lead track of red \(shared\) ([0-9.]+)', txt)]
    loss = [0.0, 0.5, 1.0]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
    fig.suptitle('4단계 검증: 윙맨의 레이더 트랙이 링크를 통해 장기에게 가는가', x=0.01, ha='left', fontsize=13, fontweight='bold')
    # geometry (km): lead at (0,0) nose north, wingman 5 km east nose east, reds 50 km east
    a0.add_patch(Wedge((0, 0), 80, 90 - 60, 90 + 60, color=BLUE, alpha=0.08, lw=0))
    a0.add_patch(Wedge((5, 0), 80, -60, 60, color=BLUE, alpha=0.16, lw=0))
    a0.plot(0, 0, '^', color=BLUE, ms=11, mec='white', mew=2)
    a0.plot(5, 0, '>', color=BLUE, ms=11, mec='white', mew=2)
    a0.plot([50, 50], [2, -2], 'o', color=RED, ms=9, mec='white', mew=2)
    a0.annotate('파랑 장기 (북쪽을 봄)', (0, 0), xytext=(-8, -18), textcoords='offset points', ha='center', fontsize=9)
    a0.annotate('파랑 윙맨 (동쪽을 봄)', (5, 0), xytext=(0, -30), textcoords='offset points', ha='left', fontsize=9)
    a0.annotate('빨강 2기 (50 km 동쪽)', (50, 2), xytext=(0, 10), textcoords='offset points', ha='center', fontsize=9)
    a0.text(-30, 55, '장기 레이더\n(±60°, 80 km)', fontsize=9, color=INK2, ha='center')
    a0.text(62, 30, '윙맨 레이더', fontsize=9, color=INK2, ha='center')
    a0.set_xlim(-60, 90)
    a0.set_ylim(-45, 85)
    a0.set_aspect('equal')
    a0.set_xlabel('동쪽 (km)')
    a0.set_ylabel('북쪽 (km)')
    a0.set_title('(가) 시험 배치: 빨강은 장기 레이더 밖, 윙맨 레이더 안', loc='left')

    x = np.arange(3)
    a1.bar(x, vals, width=0.5, color=INK2, zorder=2)
    a1.plot(x, [1 - l for l in loss], ls='none', marker='_', ms=40, mew=2, color=INK, zorder=3, label='기대값 (1 − 손실률)')
    for xi, v in zip(x, vals):
        a1.text(xi, v + 0.03, f'{v:.3f}', ha='center', va='bottom', fontsize=10, color=INK)
    a1.set_xticks(x)
    a1.set_xticklabels([f'링크 손실 {l:g}' for l in loss])
    a1.set_ylim(0, 1.15)
    a1.set_ylabel('장기가 빨강 트랙을 가진 비율')
    a1.set_title('(나) 교전 512개 × 200번 추첨의 평균', loc='left')
    a1.legend(frameon=False, loc='upper right')
    a1.text(0.02, -0.2, '장기 자기 레이더로 본 비율은 세 경우 모두 0.000, 윙맨은 1.000.\n'
            '매 순간 "장기 트랙 = 윙맨 레이더 AND 링크"가 정확히 성립 (PASS).', transform=a1.transAxes, fontsize=9, color=INK2)
    fig.savefig(os.path.join(OUT, 'week1_3_link.png'), dpi=150, bbox_inches='tight', facecolor='white')
    return dict(link=vals)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    data = {}
    data.update(fig_env())
    print('figure 1 done')
    data.update(fig_link())
    print('figure 3 done')
    data.update(fig_equivalence())
    print('figure 2 done')
    torch.save(data, os.path.join(OUT, 'week1_data.pt'))
