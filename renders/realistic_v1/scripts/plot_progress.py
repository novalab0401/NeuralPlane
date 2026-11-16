import json
import time
import urllib.parse
import urllib.request
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUN = '2026-11-13_14-56-13_Control_control_realistic_F16_ppo_realistic_v1'
OUT = '/home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane/renders/realistic_v1/figures/training_progress.png'
TOTAL_STEPS = 300  # million

SURFACE, INK, INK2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8984', '#e6e5e1'
BLUE = '#2a78d6'
from matplotlib import font_manager
for f in ('Regular', 'Bold'):
    font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{f}.ttc')
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})  # the .ttc also holds Hangul


def get(tag):
    q = urllib.parse.urlencode(dict(run=RUN, tag=tag))
    d = json.load(urllib.request.urlopen(f'http://localhost:6006/data/plugin/scalars/scalars?{q}'))
    return [s / 1e6 for _, s, _ in d], [v for _, _, v in d], [w for w, _, _ in d]


def style(ax, title, subtitle):
    ax.set_facecolor(SURFACE)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc='left', fontsize=12, color=INK, fontweight='bold', pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=INK2, va='bottom')
    ax.set_xlabel('학습 스텝 (백만)', fontsize=9, color=INK2)


def line(ax, x, y, label_fmt):
    ax.plot(x, y, color=BLUE, linewidth=2, solid_capstyle='round')
    ax.plot(x, y, 'o', color=BLUE, markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.annotate(label_fmt(y[-1]), (x[-1], y[-1]), xytext=(8, 0), textcoords='offset points',
                fontsize=10, color=INK, va='center', fontweight='bold')


x, rew, wall = get('average_episode_rewards')
_, vloss, _ = get('value_loss')
_, cgrad, _ = get('critic_grad_norm')
elapsed = (wall[-1] - wall[0]) / 60 + 3.75
remaining = elapsed / x[-1] * (TOTAL_STEPS - x[-1])

fig = plt.figure(figsize=(12, 8.2), facecolor=SURFACE)
gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.62, wspace=0.18)

ax = fig.add_subplot(gs[0, :])
style(ax, '평균 episode reward',
      f'높을수록 좋음 · {x[-1]:.0f}M / {TOTAL_STEPS}M 스텝 ({x[-1] / TOTAL_STEPS * 100:.0f}%) · '
      f'경과 {elapsed:.0f}분, 남은 시간 약 {remaining:.0f}분 (추정)')
line(ax, x, rew, lambda v: f'{v:.0f}')
i_min = min(range(len(rew)), key=lambda i: rew[i])
ax.annotate(f'바닥 {rew[i_min]:.0f}\n(초반 탐험 구간)', (x[i_min], rew[i_min]), xytext=(14, -6),
            textcoords='offset points', fontsize=9, color=INK2, va='top')
ax.set_xlim(0, TOTAL_STEPS)
ax.set_ylim(min(rew) - 110, max(rew) + 60)
ax.axvspan(x[-1], TOTAL_STEPS, color=GRID, alpha=0.35, linewidth=0)
ax.text((x[-1] + TOTAL_STEPS) / 2, 0.5, '아직 학습 전 구간', transform=ax.get_xaxis_transform(),
        ha='center', va='center', fontsize=10, color=MUTED)

ax = fig.add_subplot(gs[1, 0])
style(ax, 'value_loss (critic 예측 오차)', '낮을수록 critic이 상태 가치를 정확히 예측')
line(ax, x, vloss, lambda v: f'{v:.0f}')

ax = fig.add_subplot(gs[1, 1])
style(ax, 'critic_grad_norm (critic 업데이트 크기)', '크게 흔들리면 critic 학습이 불안정')
line(ax, x, cgrad, lambda v: f'{v:.0f}')

fig.suptitle(f'현실화 F-16 control 학습 진행 상황  ({time.strftime("%H:%M")} 기준, 2000대 병렬)',
             x=0.06, y=0.985, ha='left', fontsize=14, color=INK, fontweight='bold')
fig.subplots_adjust(left=0.06, right=0.95, top=0.88, bottom=0.08)
fig.savefig(OUT, dpi=130, facecolor=SURFACE)
print(OUT)
