"""Fly the latest checkpoint of the realistic run for one episode per aircraft and draw 3D tracks."""
import contextlib
import glob
import io
import os
import re
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.mplot3d.art3d import Line3DCollection

ROOT = '/home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane'
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + '/renders/analysis_report/scripts')
from envs.control_env import ControlEnv
from algorithms.ppo.ppo_actor import PPOActor
from eval_robust import Args

RUN = ROOT + '/scripts/runs/2026-11-13_19-50-43_Control_control_realistic_F16_ppo_realistic_v1_cont'
OUT = '/home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane/renders/realistic_v1/figures/track_chart.png'
N, SEED, DT = 4, int(sys.argv[1]) if len(sys.argv) > 1 else 7, 0.02

ckpt = max(glob.glob(RUN + '/episode_*'), key=lambda p: int(p.rsplit('_', 1)[1]))
it = int(ckpt.rsplit('_', 1)[1])
device = 'cpu'
torch.set_num_threads(2)

env = ControlEnv(num_envs=N, config='control_realistic', model='F16', random_seed=SEED, device=device)
args = Args()
pol = PPOActor(args, env.observation_space, env.action_space, device=torch.device(device))
pol.load_state_dict(torch.load(ckpt + '/actor_latest.pt', map_location=device))
pol.eval()

obs = env.reset()
rnn = torch.zeros((N, 1, 128))
masks = torch.ones((N, 1))
targets = dict(pitch=env.task.target_pitch.clone(), heading=env.task.target_heading.clone(),
               vt=env.task.target_vt.clone(), vt0=env.model.get_vt().clone())
log = {k: [] for k in ('e', 'n', 'alt', 'pitch', 'heading', 'vt')}
active = np.ones(N, bool)
outcome = [None] * N
with torch.no_grad():
    for t in range(2500):
        a, _, rnn = pol(obs, rnn, masks, deterministic=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            obs, r, done, bad, _, _ = env.step(a)
        n_, e_, alt_ = env.model.get_position()
        _, p_, h_ = env.model.get_posture()
        for k, v in zip(log, (e_, n_, alt_, p_, h_, env.model.get_vt())):
            log[k].append(v.numpy().copy())
        reasons = re.findall(r'\) ([a-z ]+!)', buf.getvalue())
        for i in range(N):
            if active[i] and (done[i] or bad[i]):
                active[i] = False
                outcome[i] = (bool(done[i]), (t + 1) * DT, reasons)
        if not active.any():
            break
log = {k: np.array(v) for k, v in log.items()}
np.savez(OUT.replace('.png', '.npz'), it=it, **log,
         **{f'target_{k}': v.numpy() for k, v in targets.items()},
         ok=np.array([o[0] for o in outcome]), t_end=np.array([o[1] for o in outcome]),
         reason=np.array([o[2][0] if o[2] else '?' for o in outcome]))

# ---- plot ----
for f in ('Regular', 'Bold'):
    font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{f}.ttc')
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})
SURFACE, INK, INK2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8984', '#e6e5e1'
ACTUAL, TARGET, OK, FAIL = '#2a78d6', '#eb6834', '#1baf7a', '#e34948'
cmap = LinearSegmentedColormap.from_list('blue_seq', ['#86b6ef', '#3987e5', '#1c5cab', '#0d366b'])
TOL = dict(pitch=5.0, heading=5.0, vt=20.0)  # success tolerance in unreach_posture.py
wrap = lambda d: (d + 180) % 360 - 180

fig = plt.figure(figsize=(14, 5.2 * N), facecolor=SURFACE)
outer = fig.add_gridspec(N, 2, width_ratios=[1.15, 1], hspace=0.38, wspace=0.12,
                         left=0.03, right=0.97, top=0.905, bottom=0.02)
for i in range(N):
    ok, t_end, reasons = outcome[i]
    k = int(round(t_end / DT))
    tt = np.arange(1, k + 1) * DT
    e, n, z = log['e'][:k, i], log['n'][:k, i], log['alt'][:k, i]
    tp = np.degrees(targets['pitch'][i].item())
    th = np.degrees(targets['heading'][i].item())
    tv = targets['vt'][i].item()
    pitch = np.degrees(log['pitch'][:k, i])
    heading = th + wrap(np.degrees(log['heading'][:k, i]) - th)  # drawn next to the target, no 360 jumps
    vt = log['vt'][:k, i]
    status = f'[성공] {t_end:.1f}초에 세 목표 동시 도달' if ok else \
        f'[실패] {t_end:.0f}초 안에 도달 못함' if 'unreach' in (reasons[0] if reasons else '') else \
        f'[실패] {t_end:.1f}초, {reasons[0] if reasons else "?"}'

    # 3D track + target direction
    ax = fig.add_subplot(outer[i, 0], projection='3d')
    ax.set_facecolor(SURFACE)
    pts = np.stack([e, n, z], 1)
    seg = np.stack([pts[:-1], pts[1:]], 1)
    lc = Line3DCollection(seg, cmap=cmap, norm=Normalize(0, t_end), linewidth=2.2)
    lc.set_array(tt[:-1])
    ax.add_collection(lc)
    span = max(np.ptp(e), np.ptp(n), np.ptp(z), 3000)
    d = np.array([np.cos(np.radians(tp)) * np.sin(np.radians(th)),
                  np.cos(np.radians(tp)) * np.cos(np.radians(th)), np.sin(np.radians(tp))]) * span * 0.6
    tip = pts[0] + d
    ax.plot(*zip(pts[0], tip), color=TARGET, linestyle=(0, (4, 3)), linewidth=2)
    ax.scatter(*tip, s=60, marker='*', color=TARGET, depthshade=False)
    ax.scatter(*pts[0], s=45, color='#ffffff', edgecolor=INK, linewidth=1.2, depthshade=False)
    ax.scatter(*pts[-1], s=70, marker='^', color=OK if ok else FAIL, edgecolor=INK, linewidth=0.8, depthshade=False)
    allp = np.vstack([pts, tip])
    for setter, col in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)):
        c = (allp[:, col].min() + allp[:, col].max()) / 2
        setter(c - span * 0.6, c + span * 0.6)
    ax.set_xlabel('동쪽 (ft)', fontsize=8, color=INK2, labelpad=4)
    ax.set_ylabel('북쪽 (ft)', fontsize=8, color=INK2, labelpad=4)
    ax.set_zlabel('고도 (ft)', fontsize=8, color=INK2, labelpad=6)
    ax.tick_params(labelsize=7, colors=INK2, pad=0)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor('#f3f2ef'); axis.pane.set_edgecolor(GRID)
    ax.view_init(elev=20, azim=-60)
    ax.set_title(f'비행기 {i + 1}   {status}\n목표: pitch {tp:+.0f}°, heading {th:+.0f}°, 속도 {tv:.0f} ft/s '
                 f'(시작 {targets["vt0"][i].item():.0f})', fontsize=10.5, color=INK, loc='left', pad=0,
                 fontweight='bold')

    # time series vs target with success band
    inner = outer[i, 1].subgridspec(3, 1, hspace=0.18)
    for j, (name, y, tgt, unit) in enumerate((('pitch', pitch, tp, '°'), ('heading', heading, th, '°'),
                                               ('속도', vt, tv, ' ft/s'))):
        a2 = fig.add_subplot(inner[j])
        a2.set_facecolor(SURFACE)
        tol = TOL['vt' if name == '속도' else name]
        a2.axhspan(tgt - tol, tgt + tol, color=TARGET, alpha=0.13, linewidth=0)
        a2.axhline(tgt, color=TARGET, linestyle=(0, (4, 3)), linewidth=1.6)
        a2.plot(tt, y, color=ACTUAL, linewidth=2)
        a2.set_xlim(0, t_end)
        lo, hi = min(y.min(), tgt - tol), max(y.max(), tgt + tol)
        a2.set_ylim(lo - (hi - lo) * 0.12, hi + (hi - lo) * 0.12)
        for side in ('top', 'right', 'left'):
            a2.spines[side].set_visible(False)
        a2.spines['bottom'].set_color(GRID)
        a2.tick_params(labelsize=7.5, colors=INK2, length=0)
        a2.grid(axis='y', color=GRID, linewidth=0.7)
        a2.set_ylabel(f'{name}', fontsize=8.5, color=INK2)
        a2.text(1.0, 0.96, f'최종 {y[-1]:.0f}{unit} / 목표 {tgt:.0f}{unit}', transform=a2.transAxes,
                ha='right', va='top', fontsize=8, color=INK)
        if j < 2:
            a2.set_xticklabels([])
        else:
            a2.set_xlabel('시간 (초)', fontsize=8, color=INK2)

fig.suptitle(f'F-16 비행 궤적과 목표 추종: 최종 정책 (이어서 학습 episode_{it}, 총 약 {300 + (it + 1) * 6}M 스텝)',
             x=0.03, y=0.995, ha='left', fontsize=14.5, fontweight='bold', color=INK)
fig.text(0.03, 0.995 - 0.42 / (5.2 * N) * 2.2,
         '왼쪽 3D: 파란 선 = 실제 궤적(진할수록 나중), 주황 점선 ★ = 목표 방향(목표 pitch·heading으로 곧게 날 때), '
         '○ 시작, ▲ 끝(초록 성공 / 빨강 실패)\n'
         '오른쪽: 파란 선 = 실제, 주황 점선 = 목표, 주황 띠 = 성공 허용 범위(pitch·heading ±5°, 속도 ±20 ft/s). '
         '세 값이 동시에 띠 안에 들어가는 순간 성공', fontsize=9, color=INK2, va='top')
fig.savefig(OUT, dpi=110, facecolor=SURFACE)
print(OUT, ckpt, outcome)
