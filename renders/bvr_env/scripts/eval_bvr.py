"""
Fly BVR fights between two pilots, count how they end, and draw one of them.

    python renders/bvr_env/scripts/eval_bvr.py <config> <red> [<blue>] [--fights N] [--out NAME] [--seed S]

A pilot is  rule    fly straight at the enemy, launch inside a range drawn per fight
            hold    fly straight at the enemy, never launch
            random  every option at random each second
            <experiment>/<episode>   a trained policy, e.g. bvr_selfplay/90 (found under scripts/runs)
In bvr_dodge blue is always the rule. Trained policies act deterministically.

Prints the outcome table and writes, next to this folder:
    <NAME>.png    fight 0: map with both aircraft and every missile, range, altitude, and the chosen headings
    <NAME>.acmi   the same fight for Tacview
"""
import argparse
import glob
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
from envs.bvr_env import BVREnv, MissileModel, _ControlPolicyArgs  # noqa: E402
from utils.utils import enu_to_geodetic  # noqa: E402  (envs/ is put on the path by bvr_env)
from algorithms.ppo.ppo_actor import PPOActor  # noqa: E402

for f in ('Regular', 'Bold'):
    font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{f}.ttc')
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})  # the .ttc also holds Hangul
SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
TEAM = ('#eb6834', '#2a78d6')          # red aircraft drawn in orange, blue in blue
NAME = ('빨강', '파랑')
DEV = 'cuda:0'


class Pilot:
    def __init__(self, spec, env, rows):
        self.spec, self.env, self.rows = spec, env, rows
        if '/' in spec:
            exp, ep = spec.split('/')
            runs = sorted(glob.glob(f'{ROOT}/scripts/runs/*_BVR_*_ppo_{exp}'))
            if not runs:
                sys.exit(f'no run named {exp} under scripts/runs')
            self.actor = PPOActor(_ControlPolicyArgs(), env.observation_space, env.action_space, device=torch.device(DEV))
            self.actor.load_state_dict(torch.load(f'{runs[-1]}/episode_{ep}/actor_latest.pt', map_location=DEV))
            self.actor.eval()
            self.rnn = torch.zeros((len(rows), 1, 128), device=DEV)
            self.masks = torch.ones((len(rows), 1), device=DEV)

    def act(self, obs_all, restarted):
        """obs_all: observation of every aircraft; restarted: rows whose fight just began."""
        if '/' in self.spec:
            self.rnn[restarted[self.rows]] = 0
            with torch.no_grad():
                a, _, self.rnn = self.actor(obs_all[self.rows], self.rnn, self.masks, deterministic=True)
            return a.long()
        if self.spec == 'random':
            return torch.stack([torch.randint(0, int(k), (len(self.rows),), device=DEV) for k in self.env.action_space.nvec], -1)
        a = self.env.scripted_action()[self.rows]
        if self.spec == 'hold':
            a[:, 3] = 0
        return a


def style(ax, title, ylabel, xlabel=''):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc='left', fontsize=10.5, color=INK, fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(AXIS)


def draw(trace, env, title, path):
    M = env.M
    t = np.array([f['t'] for f in trace])
    pos = np.stack([f['pos'] for f in trace]) / 1000                 # (T, 2, 3) km
    alive = np.stack([f['alive'] for f in trace])
    m_pos = np.stack([f['m_pos'] for f in trace]) / 1000             # (T, 2M, 3)
    m_status = np.stack([f['m_status'] for f in trace])
    used = np.stack([f['used'] for f in trace])
    action = np.stack([f['action'] for f in trace])
    offsets = np.abs(np.array(env.config.heading_offsets_deg))[action[:, :, 0]]

    fig = plt.figure(figsize=(13, 7.2), facecolor=SURFACE)
    grid = fig.add_gridspec(3, 2, width_ratios=(1.15, 1), hspace=0.55, wspace=0.16)
    ax = fig.add_subplot(grid[:, 0])
    style(ax, '위에서 본 교전 (굵은 선 = 전투기, 가는 선 = 미사일)', '북쪽 (km)', '동쪽 (km)')
    for i in range(2):
        fly = alive[:, i]
        last = max(int(fly.sum()) - 1, 0)
        ax.plot(pos[fly, i, 1], pos[fly, i, 0], color=TEAM[i], linewidth=2.4)
        ax.scatter(pos[0, i, 1], pos[0, i, 0], s=45, color=TEAM[i], edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.annotate(f'{NAME[i]} 출발', (pos[0, i, 1], pos[0, i, 0]), textcoords='offset points', xytext=(8, 6), fontsize=8.5, color=INK2)
        if not alive[-1, i]:
            ax.scatter(pos[last, i, 1], pos[last, i, 0], s=90, marker='X', color=INK, zorder=5)
            ax.annotate(f'{NAME[i]} 격추·상실', (pos[last, i, 1], pos[last, i, 0]), textcoords='offset points', xytext=(8, -12), fontsize=8.5, color=INK2)
        for j in range(M):
            k = i * M + j
            fl = m_status[:, k] == MissileModel.LAUNCHED
            if fl.any():
                ax.plot(m_pos[fl, k, 1], m_pos[fl, k, 0], color=TEAM[i], linewidth=1.0, linestyle=(0, (4, 2)))
                end = np.nonzero(fl)[0][-1]
                hit = m_status[min(end + 1, len(t) - 1), k] == MissileModel.HIT
                ax.scatter(m_pos[end, k, 1], m_pos[end, k, 0], s=22, marker='o' if hit else 'x', color=TEAM[i], zorder=4)
    ax.set_aspect('equal', adjustable='datalim')

    rng = np.linalg.norm(pos[:, 0] - pos[:, 1], axis=1)
    a1 = fig.add_subplot(grid[0, 1])
    style(a1, '두 전투기 사이 거리 (세로선 = 미사일 발사: 위쪽 빨강, 아래쪽 파랑)', 'km')
    a1.plot(t, rng, color=INK2, linewidth=2)
    for i in range(2):
        for k in np.nonzero(np.diff(used[:, i]) > 0)[0]:
            a1.axvline(t[k + 1], ymin=0.5 * (1 - i), ymax=1 - 0.5 * i, color=TEAM[i], linewidth=1.2)   # red upper half, blue lower
    a1.set_ylim(0, None)
    a2 = fig.add_subplot(grid[1, 1], sharex=a1)
    style(a2, '고도', '천 ft')
    a3 = fig.add_subplot(grid[2, 1], sharex=a1)
    style(a3, '선택한 비행 방향 (적 방향 기준: 0° = 적을 향해, 180° = 등지고)', '도', '시간 (초)')
    for i in range(2):
        fly = alive[:, i]
        a2.plot(t[fly], pos[fly, i, 2] * 1000 / 0.3048 / 1000, color=TEAM[i], linewidth=2)
        a2.text(t[fly][-1] + 1, pos[fly, i, 2][-1] * 1000 / 0.3048 / 1000, NAME[i], fontsize=8.5, color=INK2, va='center')
        a3.step(t[fly], offsets[fly, i], color=TEAM[i], linewidth=1.6, where='post')
    a3.set_yticks([0, 45, 90, 135, 180])
    a3.set_ylim(-8, 188)
    a1.set_xlim(0, t[-1] * 1.08)
    fig.suptitle(title, x=0.012, ha='left', fontsize=13, color=INK, fontweight='bold')
    fig.savefig(path, dpi=140, bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)


def write_acmi(trace, env, path):
    M = env.M
    with open(path, 'w', encoding='utf-8') as f:
        f.write("FileType=text/acmi/tacview\nFileVersion=2.0\n0,ReferenceTime=2026-01-01T00:00:00Z\n")
        gone = set()
        for fr in trace:
            f.write(f"#{fr['t']:.2f}\n")
            for i in range(2):
                n, e, u = fr['pos'][i]
                lat, lon, alt = enu_to_geodetic(float(e), float(n), float(u), 0, 0, 0)
                roll, pitch, yaw = np.degrees(fr['att'][i])
                if fr['alive'][i]:
                    f.write(f"{100 + i},T={lon}|{lat}|{alt}|{roll}|{pitch}|{yaw},Name=F-16,Color={'Red' if i == 0 else 'Blue'}\n")
                elif 100 + i not in gone:
                    gone.add(100 + i)
                    f.write(f"-{100 + i}\n")
            for k in range(2 * M):
                uid = 200 + k
                if fr['m_status'][k] == MissileModel.LAUNCHED:
                    n, e, u = fr['m_pos'][k]
                    lat, lon, alt = enu_to_geodetic(float(e), float(n), float(u), 0, 0, 0)
                    f.write(f"{uid},T={lon}|{lat}|{alt},Name=AIM-120C,Type=Weapon+Missile,Color={'Red' if k < M else 'Blue'}\n")
                elif fr['m_status'][k] in (MissileModel.HIT, MissileModel.MISS) and uid not in gone:
                    gone.add(uid)
                    f.write(f"-{uid}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('config')
    p.add_argument('red')
    p.add_argument('blue', nargs='?', default='rule')
    p.add_argument('--fights', type=int, default=1000)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--out', default=None)
    args = p.parse_args()

    env = BVREnv(num_envs=args.fights, config=args.config, random_seed=args.seed, device=DEV)
    env.reset()
    rows = torch.arange(env.n, device=DEV)
    pilots = [Pilot(args.red, env, rows[0::2])]
    if env.opponent == 'self':
        pilots.append(Pilot(args.blue, env, rows[1::2]))
    else:
        args.blue = 'rule'
    env.record = True
    trace, tracing = [], True
    outcome = torch.zeros(args.fights, dtype=torch.long, device=DEV)      # of each env's first fight
    restarted = torch.ones(env.n, dtype=torch.bool, device=DEV)
    first_outcome_0 = 0
    while (outcome == 0).any():
        obs = env._obs()
        action = torch.zeros((env.n, 4), dtype=torch.long, device=DEV)
        for pilot in pilots:
            action[pilot.rows] = pilot.act(obs, restarted)
        env.step(action[env.learner])
        ended = env.outcome != 0
        outcome = torch.where((outcome == 0) & ended, env.outcome, outcome)
        restarted = ended.repeat_interleave(2)
        if tracing and bool(ended[0]):
            trace, tracing, env.record, first_outcome_0 = list(env.trace), False, False, int(env.outcome[0])
    st = env.pop_stats()

    share = lambda code: float((outcome == code).float().mean()) * 100
    print(f"\n=== {args.config}: red = {args.red}, blue = {args.blue}; first fight of {args.fights} parallel envs, seed {args.seed} ===")
    print(f"red wins (only red left)   {share(1):5.1f}%")
    print(f"blue wins (only blue left) {share(2):5.1f}%")
    print(f"both lost                  {share(3):5.1f}%")
    print(f"draw                       {share(4):5.1f}%")
    print("over every fight flown meanwhile (later fights of quickly finished envs included):")
    for k in ('shot down', 'flew out of limits', 'launches per aircraft', 'hits per launch', 'launch range (km)', 'fight length (s)'):
        print(f"    {k:26s} {st.get('bvr/' + k, 0):8.3f}")

    name = args.out or f"fight_{args.config}_{args.red.replace('/', '-')}_vs_{args.blue.replace('/', '-')}"
    out = os.path.join(os.path.dirname(HERE), name)
    result = {1: '빨강만 남음', 2: '파랑만 남음', 3: '둘 다 상실', 4: '무승부'}[first_outcome_0]
    draw(trace, env, f"{args.config}: 빨강 = {args.red}, 파랑 = {args.blue}. 결과: {result} ({trace[-1]['t']:.0f}초)", out + '.png')
    # Tacview: the same writer as renders/lag_transfer (LAG's origin, events for launches, hits and losses)
    sys.path.insert(0, os.path.join(ROOT, 'renders', 'lag_transfer', 'scripts'))
    import acmi
    acmi.write(out + '.acmi', [dict(label=f"{env.config.aircraft_model}", k=0, frames=trace)],
               title=f"{args.config}: red {args.red}, blue {args.blue}", comments=f"fight 0: {result}")
    print(f"fight 0 drawn to {out}.png, Tacview file {out}.acmi")


if __name__ == '__main__':
    main()
