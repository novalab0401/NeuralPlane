"""Record every signal of the final policy's flights at 50 Hz -> one CSV + one chart per aircraft.

Same 4 flights as track_chart.py / track_anim.py (seed 7). Output: renders/realistic_v1/data/
"""
import contextlib
import io
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = '/home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane'
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + '/renders/analysis_report/scripts')
from envs.control_env import ControlEnv
from algorithms.ppo.ppo_actor import PPOActor
from eval_robust import Args

CKPT = ROOT + '/scripts/runs/2026-11-13_19-50-43_Control_control_realistic_F16_ppo_realistic_v1_cont/episode_49'
OUT = ROOT + '/renders/realistic_v1/data'
N, SEED, DT = 4, 7, 0.02
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(2)

env = ControlEnv(num_envs=N, config='control_realistic', model='F16', random_seed=SEED, device='cpu')
pol = PPOActor(Args(), env.observation_space, env.action_space, device=torch.device('cpu'))
pol.load_state_dict(torch.load(CKPT + '/actor_latest.pt', map_location='cpu'))
pol.eval()
obs = env.reset()
rnn = torch.zeros((N, 1, 128))
masks = torch.ones((N, 1))
tgt = dict(pitch=np.degrees(env.task.target_pitch.numpy().copy()), heading=np.degrees(env.task.target_heading.numpy().copy()),
           vt=env.task.target_vt.numpy().copy())
deg = np.degrees
cols = ['time_s', 'target_pitch_deg', 'target_heading_deg', 'target_vt_fts',
        'pitch_deg', 'heading_deg', 'vt_fts', 'roll_deg', 'altitude_ft',
        'alpha_deg', 'beta_deg', 'p_roll_rate_dps', 'q_pitch_rate_dps', 'r_yaw_rate_dps', 'nz_g',
        'thrust_lbs', 'elevator_deg', 'aileron_deg', 'rudder_deg',
        'action_thrust', 'action_elevator', 'action_aileron', 'action_rudder', 'reward']
rows = [[] for _ in range(N)]
active = np.ones(N, bool)
result = [None] * N
with torch.no_grad():
    for t in range(2500):
        a, _, rnn = pol(obs, rnn, masks, deterministic=True)
        with contextlib.redirect_stdout(io.StringIO()):
            obs, r, done, bad, _, _ = env.step(a)
        s, u = env.model.s.numpy(), env.model.u.numpy()
        _, _, nz = env.model.get_accels()
        act = torch.clamp(a, -1, 1).numpy()
        for i in np.nonzero(active)[0]:
            rows[i].append([(t + 1) * DT, tgt['pitch'][i], tgt['heading'][i], tgt['vt'][i],
                            deg(s[i, 4]), deg(s[i, 5]), s[i, 6], deg(s[i, 3]), s[i, 2],
                            deg(s[i, 7]), deg(s[i, 8]), deg(s[i, 9]), deg(s[i, 10]), deg(s[i, 11]), float(nz[i]),
                            u[i, 0], u[i, 1], u[i, 2], u[i, 3], *act[i], float(r.view(-1)[i])])
            if done.view(-1)[i] or bad.view(-1)[i]:
                active[i] = False
                result[i] = ('success' if done.view(-1)[i] else 'failure', (t + 1) * DT)
        if not active.any():
            break

# ---- CSV ----
for i in range(N):
    np.savetxt(f'{OUT}/flight{i + 1}.csv', np.array(rows[i]), delimiter=',', header=','.join(cols), comments='', fmt='%.5g')

# ---- charts ----
for f in ('Regular', 'Bold'):
    font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{f}.ttc')
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})
SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e6e5e1'
C = ['#2a78d6', '#1baf7a', '#7b5cd6', '#c2410c']  # series order: blue, green, purple, brown
TARGET, LIMIT = '#eb6834', '#8a8984'
wrap = lambda d: (d + 180) % 360 - 180

for i in range(N):
    d = {c: np.array(rows[i])[:, k] for k, c in enumerate(cols)}
    t = d['time_s']
    th = d['target_heading_deg'][0]
    d['heading_deg'] = th + wrap(d['heading_deg'] - th)
    d['reward_shaped'] = d['reward'].copy()
    d['reward_shaped'][-1] -= 200 if result[i][0] == 'success' else -200
    # (title, [(column, label)], target column or None, tolerance, limits)
    panels = [
        ('pitch (°)', [('pitch_deg', 'pitch')], 'target_pitch_deg', 5, None),
        ('heading (°)', [('heading_deg', 'heading')], 'target_heading_deg', 5, None),
        ('속도 (ft/s)', [('vt_fts', '속도')], 'target_vt_fts', 20, (300, 900)),
        ('roll (°)', [('roll_deg', 'roll')], None, None, None),
        ('고도 (ft)', [('altitude_ft', '고도')], None, None, (5000, None)),
        ('받음각 α / 옆미끄럼각 β (°)', [('alpha_deg', 'α'), ('beta_deg', 'β')], None, None, None),
        ('각속도 (°/s)', [('p_roll_rate_dps', 'p (roll)'), ('q_pitch_rate_dps', 'q (pitch)'), ('r_yaw_rate_dps', 'r (yaw)')], None, None, None),
        ('수직 하중 Nz (g)', [('nz_g', 'Nz')], None, None, None),
        ('추력 (lbs)', [('thrust_lbs', '추력')], None, None, (1000, 19000)),
        ('엘리베이터 (°)', [('elevator_deg', '엘리베이터')], None, None, (-25, 25)),
        ('에일러론 (°)', [('aileron_deg', '에일러론')], None, None, (-21.5, 21.5)),
        ('러더 (°)', [('rudder_deg', '러더')], None, None, (-30, 30)),
        ('신경망 출력 (−1~+1)', [('action_thrust', '추력'), ('action_elevator', '엘리베이터'),
                                 ('action_aileron', '에일러론'), ('action_rudder', '러더')], None, None, (-1, 1)),
        ('step reward (마지막 순간의 성공 +200 / 실패 −200은 그래프에서 제외)', [('reward_shaped', 'reward')], None, None, None),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(13, 1.55 * len(panels) + 1.2), sharex=True, facecolor=SURFACE)
    for ax, (title, series, tcol, tol, lim) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        if tcol:
            tv = d[tcol][0]
            ax.axhspan(tv - tol, tv + tol, color=TARGET, alpha=0.13, linewidth=0)
            ax.axhline(tv, color=TARGET, linestyle=(0, (4, 3)), linewidth=1.4)
        for j, (c, label) in enumerate(series):
            ax.plot(t, d[c], color=C[j], linewidth=1.3, label=label)
        if lim:
            for v in lim:
                if v is not None:
                    ax.axhline(v, color=LIMIT, linestyle=':', linewidth=1)
        if len(series) > 1:
            ax.legend(loc='lower right', bbox_to_anchor=(1, 1.0), fontsize=7.5, ncol=len(series), frameon=False,
                      labelcolor=INK2, borderaxespad=0.1)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color(GRID)
        ax.tick_params(labelsize=7.5, colors=INK2, length=0)
        ax.grid(axis='y', color=GRID, linewidth=0.7)
        ax.set_title(title, loc='left', fontsize=9, color=INK, pad=3, fontweight='bold')
    axes[-1].set_xlabel('시간 (초)', fontsize=8.5, color=INK2)
    axes[-1].set_xlim(0, t[-1])
    res, tend = result[i]
    fig.suptitle(f'비행기 {i + 1}: 전체 비행 데이터 ({"성공" if res == "success" else "실패"}, {tend:.1f}초)  ·  '
                 f'목표 pitch {d["target_pitch_deg"][0]:+.0f}°, heading {th:+.0f}°, 속도 {d["target_vt_fts"][0]:.0f} ft/s',
                 x=0.06, y=0.995, ha='left', fontsize=12.5, fontweight='bold', color=INK)
    fig.text(0.06, 0.995 - 0.5 / (1.55 * len(panels) + 1.2),
             '주황 점선·띠 = 목표와 성공 허용 범위 · 회색 점선 = 물리적 한계(조종면 최대각, 추력 범위) 또는 허용 비행 범위 · 0.02초(50 Hz) 간격 기록',
             fontsize=8.5, color=INK2)
    fig.subplots_adjust(left=0.06, right=0.98, top=1 - 1.05 / (1.55 * len(panels) + 1.2), bottom=0.03, hspace=0.55)
    fig.savefig(f'{OUT}/flight{i + 1}.png', dpi=110, facecolor=SURFACE)
    plt.close(fig)
print(result)
