"""
Figures of the 2-ship behaviour tree (envs/bvr_team_bt.py) for the review note renders/bvr_team/BT_2SHIP_REVIEW.md.

  figures/bt2_structure.png   what flows where: red's observation rows -> sort (lead) -> radio -> tree -> 5 actions
  figures/bt2_obs_map.png     the 65 numbers of a red row: which the tree reads, and where each comes from
  figures/bt2_baselines.png   fights against the tree (renders/bvr_team/results/check_team_bt.txt), if it exists

python renders/bvr_team/scripts/plot_team_bt.py
"""
import os
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, '..', 'figures')
RES = os.path.join(HERE, '..', 'results', 'check_team_bt.txt')
RED, BLUE = '#ec4647', '#257de0'
INK, INK2, GRID, PALE = '#191919', '#666666', '#e6e6e6', '#f5f5f5'
# where a number comes from (red's point of view)
SRC = {'own': ('#3d3d3d', '자기 기체 (계기)'),
       'picture': ('#00b894', '빨강의 그림: 레이더 트랙·링크·추측항법'),
       'ideal': ('#f47230', '시뮬레이터 참값 (이상화된 센서)'),
       'radio': ('#6a4ce2', '편대 무전·편대 비행 가정'),
       'unused': (GRID, 'BT가 읽지 않음')}
for _f in ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'):
    if os.path.exists(_f):
        font_manager.fontManager.addfont(_f)
_FAMILY = font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
plt.rcParams.update({'font.family': _FAMILY, 'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})


def box(ax, x, y, w, h, title, body='', edge=INK2, face='white', title_color=INK, size=9.5, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.008,rounding_size=0.012', fc=face, ec=edge, lw=lw))
    ax.text(x + 0.012, y + h - 0.016, title, ha='left', va='top', fontsize=size + 0.5, fontweight='bold', color=title_color)
    if body:
        ax.text(x + 0.012, y + h - 0.052, body, ha='left', va='top', fontsize=size - 0.8, color=INK, linespacing=1.45)


def arrow(ax, x0, y0, x1, y1, text='', color=INK2, dy=0.012, ha='center'):
    ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color=color, lw=1.4, shrinkA=0, shrinkB=0))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha=ha, va='bottom', fontsize=8.3, color=color)


def structure():
    fig = plt.figure(figsize=(15, 9.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis('off')
    ax.text(0.015, 0.975, '2기 BT (envs/bvr_team_bt.py) 구조: 빨강 편대가 무엇을 보고 어떻게 결정하는가', fontsize=15,
            fontweight='bold', color=INK, va='top')
    ax.text(0.015, 0.94, '한 결정(1초)마다 빨강 기체 2대가 각자 자기 관측 행만 읽는다. 시뮬레이터 내부 상태는 읽지 않는다. '
            '주황 테두리 = 1v1 BT에서 바뀐 부분, 보라 = 편대 무전 가정.', fontsize=10, color=INK2, va='top')

    # column 1: inputs
    box(ax, 0.015, 0.60, 0.215, 0.30, 'BVRTeamEnv._obs() → 빨강 행',
        '빨강 장기·윙맨 각 65개 숫자\n(파랑 정책이 받는 것과 같은 형식,\n 빨강 쪽에서 본 값)\n\n'
        '· 자기 11 · 윙맨 10\n· 적(파랑) 2대 × 16\n· 위협 미사일 7 · 내 미사일 5\n\n'
        '읽는 칸과 출처: 그림 2', edge=RED, lw=1.6)
    box(ax, 0.015, 0.355, 0.215, 0.215, '빨강의 정보 조건 (고정)',
        'red_enemy_info: tracks\nred_ally_info: true (트랙 공유)\nred_link_loss: 0.0\n\n'
        'Exp 0–3에서 바뀌는 것은 파랑의\nenemy_info·link_loss뿐', edge='#f47230', lw=1.8)
    box(ax, 0.27, 0.065, 0.25, 0.255, '조종사 뽑기 (reset)',
        '교전마다 빨강 기체마다 새로:\n발사 거리 20–45 km, 방어 시작\n15–50 km, 최후 회피 3–6 km,\n'
        '빔/드래그, 크랭크 30/60°, 2발 사격,\n선호 고도 20–34 kft, 탄 소진 시 이탈\n\n'
        '전용 난수 발생기 (seed + 104729)', edge='#f47230', lw=1.8)

    # column 2: sort
    box(ax, 0.27, 0.60, 0.25, 0.30, '① 표적 배정 Sort — 빨강 장기',
        '장기의 그림에서 두 파랑의 위치를\n시선 방향 기준으로 나눈다:\n'
        '· 좌우 차이 ≥ 앞뒤 차이 → 방위 정렬\n   장기 = 왼쪽, 윙맨 = 오른쪽\n'
        '· 앞뒤 차이가 더 크면 → 거리 정렬\n   장기 = 앞(가까운) 기, 윙맨 = 뒤 기\n\n'
        '편대 중심 거리 > 74 km(40 nm): 매번 다시\n≤ 74 km: 그 배정을 유지', edge='#f47230', lw=1.8)
    ax.text(0.282, 0.615, '→ 무전으로 윙맨에게 (완전·지연 없음)', fontsize=8.6, color='#6a4ce2', fontweight='bold', va='bottom')
    box(ax, 0.27, 0.355, 0.25, 0.215, '② 윙맨: 다른 표적',
        '장기가 살아 있으면(윙맨 칸 shown)\n장기 표적의 반대쪽을 맡는다\n'
        '장기가 없으면: 가장 가까운 살아 있는 파랑\n\n표적이 격추되면: 둘 다 남은 기로', edge='#f47230', lw=1.8)
    arrow(ax, 0.395, 0.60, 0.395, 0.572, '', color='#6a4ce2')
    box(ax, 0.015, 0.065, 0.215, 0.255, '시뮬레이터 직접 접근',
        'BT 코드가 env에서 읽는 것:\n· env.team, env.fight (행 번호표)\n· env.config (행동 목록, bt_* 범위)\n'
        '· env.n, env.k, env.A, env.device\n\n그 밖의 상태(위치·속도·잠금·미사일)는\n관측 행을 거쳐서만 들어온다',
        edge=INK, lw=1.6, face=PALE)

    arrow(ax, 0.23, 0.75, 0.27, 0.75)
    arrow(ax, 0.1225, 0.572, 0.1225, 0.60)
    ax.text(0.027, 0.372, '↑ 위 관측을 만드는 규칙', fontsize=8.6, color=INK2, va='bottom')

    # column 3: the tree
    x3, w3 = 0.56, 0.255
    box(ax, x3, 0.065, w3, 0.835, '③ 행동 트리 (Fallback, 위에서부터)', '', edge=INK2)
    leaves = [('Defend', '경고된 미사일이 방어 거리 안', 'changed',
               '방향 기준 = 미사일 방향\n(1v1: 적 방향), 30° 격자로 반올림'),
              ('  LastDitch / Notch / Drag', '135° / 90° / 180°, 강하, 최고속', 'same', ''),
              ('Skate', 'MAR 안에서 적 레이더에 잡힘', 'off', 'rwr: false라 조건이 늘 거짓\n(bt_p_skate 0, 기본 꺼짐)'),
              ('Shoot', '내 표적에 발사 가능, 발사 거리 안', 'changed', '거리 = 빨강의 추정값, 표적 = 배정된 기'),
              ('Support', '내 미사일 비행 중, 탐색기 전', 'same', '1v1 잎 그대로 (내 표적 기준 크랭크)'),
              ('Winchester', '탄 소진, 비행 중인 탄 없음', 'same', '이탈 또는 계속 접근'),
              ('Intercept', '그 밖', 'changed', '배정된 표적으로, 선호 고도, 최고속')]
    y = 0.84
    tag = {'changed': ('#f47230', '변경'), 'same': (INK2, '그대로'), 'off': (GRID, '꺼짐')}
    for name, cond, kind, note in leaves:
        h = 0.095 if note else 0.06
        col, lab = tag[kind]
        ax.add_patch(FancyBboxPatch((x3 + 0.012, y - h), w3 - 0.024, h - 0.008, boxstyle='round,pad=0.004,rounding_size=0.008',
                                    fc='white', ec=col if kind != 'off' else INK2, lw=1.6 if kind == 'changed' else 0.9,
                                    ls='--' if kind == 'off' else '-'))
        ax.text(x3 + 0.022, y - 0.014, name, fontsize=9.3, fontweight='bold', color=INK if kind != 'off' else INK2, va='top')
        ax.text(x3 + w3 - 0.02, y - 0.014, lab, fontsize=8.3, color=col if kind != 'off' else INK2, va='top', ha='right',
                fontweight='bold')
        ax.text(x3 + 0.022, y - 0.040, cond, fontsize=8.3, color=INK, va='top')
        if note:
            ax.text(x3 + 0.022, y - 0.060, note, fontsize=7.9, color=INK2, va='top', linespacing=1.3)
        y -= h + 0.012
    arrow(ax, 0.52, 0.75, x3, 0.75, '', color=INK2)
    arrow(ax, 0.52, 0.46, x3, 0.46, '', color=INK2)
    arrow(ax, 0.52, 0.19, x3, 0.19, '', color=INK2)
    for yy, t in ((0.757, '표적'), (0.467, '표적'), (0.197, '특성')):
        ax.text(0.54, yy, t, fontsize=8.2, color=INK2, ha='center', va='bottom')

    # column 4: output
    box(ax, 0.85, 0.60, 0.135, 0.30, '④ 행동 5개',
        '방위 오프셋 (표적 방향 기준)\n상승각\n속도\n발사 0/1\n표적 0/1 ← 새로 생김\n\n'
        '(1v1 BT: 4개)', edge=RED, lw=1.6)
    box(ax, 0.85, 0.355, 0.135, 0.215, 'BVRTeamEnv.step',
        '빨강 행 = BT 행동\n파랑 행 = 정책 행동\n(learner 행으로 덮어씀)\n\n그 뒤는 파랑과 같은\n비행 제어·레이더·미사일', edge=INK2)
    arrow(ax, x3 + w3, 0.75, 0.85, 0.75)
    arrow(ax, 0.9175, 0.60, 0.9175, 0.572)
    box(ax, 0.85, 0.065, 0.135, 0.255, '설정',
        'opponent: scripted\nscripted_pilot: bt\n(기본 rule = 스모크 테스트용\n 규칙, 참거리로 발사)\n\nbt_sort_km: 74',
        edge=INK2)

    legend = [Patch(fc='white', ec='#f47230', lw=1.8, label='1v1 BT에서 바뀜/새로 생김'),
              Patch(fc='white', ec=INK2, lw=1.0, label='1v1 BT 그대로'),
              Patch(fc='white', ec=INK2, ls='--', label='꺼짐'),
              Patch(fc='white', ec=RED, lw=1.6, label='빨강(적) 편대의 입력·출력')]
    ax.legend(handles=legend, loc='lower left', bbox_to_anchor=(0.012, 0.0), ncol=4, frameon=False, fontsize=9)
    out = os.path.join(FIG, 'bt2_structure.png')
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def obs_map():
    # (index range, name, source, read by the tree)
    rows = []
    self_names = ['고도', 'roll sin', 'roll cos', 'pitch sin', 'pitch cos', '속도', '상승률', 'AoA sin', '남은 탄', '남은 시간', '생존']
    for i, nm in enumerate(self_names):
        rows.append((i, nm, 'own', i in (0, 8)))
    wing = ['shown', 'link up', '방향 sin', '방향 cos', '거리', '고도차', '헤딩 sin', '헤딩 cos', '속도', '남은 탄']
    for i, nm in enumerate(wing):
        rows.append((11 + i, nm, 'radio', i == 0))
    enemy = [('known', 'picture'), ('tracked', 'picture'), ('own lock', 'picture'), ('age', 'picture'),
             ('alive', 'ideal'), ('방향 sin', 'picture'), ('방향 cos', 'picture'), ('거리', 'picture'),
             ('접근 속도', 'picture'), ('고도차', 'picture'), ('aspect sin', 'picture'), ('aspect cos', 'picture'),
             ('속도', 'picture'), ('발사 가능', 'own'), ('inside (rwr)', 'ideal'), ('편대 탄 수', 'own')]
    for j in range(2):
        for i, (nm, src) in enumerate(enemy):
            rows.append((21 + 16 * j + i, nm, src, i in (4, 5, 6, 7, 13)))
    threat = ['경고', '방향 sin', '방향 cos', '거리', '접근 속도', '고도차', '탐색기 on']
    for i, nm in enumerate(threat):
        rows.append((53 + i, nm, 'ideal', i in (0, 1, 2, 3)))
    mine = ['비행 중', '표적까지 거리', '탐색기 on', '지원 중', '윙맨만 지원']
    for i, nm in enumerate(mine):
        rows.append((60 + i, nm, 'ideal' if i else 'own', i in (0, 2)))

    fig, ax = plt.subplots(figsize=(15, 4.4))
    fig.subplots_adjust(left=0.035, right=0.99, top=0.80, bottom=0.10)
    for idx, nm, src, read in rows:
        col = SRC[src][0] if read else SRC['unused'][0]
        ax.add_patch(plt.Rectangle((idx + 0.06, 0), 0.88, 1, fc=col, ec='white', lw=0))
        ax.text(idx + 0.5, -0.06, nm, rotation=90, ha='center', va='top', fontsize=7.6,
                color=INK if read else INK2, fontweight='bold' if read else 'normal')
        if read:
            ax.text(idx + 0.5, 1.04, str(idx), ha='center', va='bottom', fontsize=7.5, color=INK)
    groups = [(0, 11, '자기 (11)'), (11, 21, '윙맨 (10)'), (21, 37, '파랑 0 (16)'), (37, 53, '파랑 1 (16)'),
              (53, 60, '위협 미사일 (7)'), (60, 65, '내 미사일 (5)')]
    for a, b, nm in groups:
        ax.plot([a + 0.1, b - 0.1], [1.32, 1.32], color=INK2, lw=1)
        ax.text((a + b) / 2, 1.36, nm, ha='center', va='bottom', fontsize=9.5, color=INK, fontweight='bold')
    ax.set_xlim(0, 65), ax.set_ylim(-1.05, 1.5), ax.axis('off')
    fig.suptitle('그림 2. 빨강 기체 관측 65칸 중 BT가 읽는 칸(색)과 그 출처 — 회색은 읽지 않음', x=0.035, ha='left',
                 fontsize=13, fontweight='bold')
    fig.text(0.035, 0.875, '파랑 0/1: 표적 배정(Sort)은 두 블록의 alive·방향·거리를 모두 읽고, 트리는 배정된 표적의 블록만 읽는다 (발사 가능 포함). '
             '번호 = 관측 인덱스. inside는 rwr: false라 늘 0 (Skate가 꺼져 있으므로 읽히지 않음).', fontsize=9.5, color=INK2)
    handles = [Patch(fc=SRC[s][0], label=SRC[s][1]) for s in ('own', 'picture', 'ideal', 'radio', 'unused')]
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.03, 0.02), ncol=5, frameon=False, fontsize=9.5)
    out = os.path.join(FIG, 'bt2_obs_map.png')
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def baselines():
    if not os.path.exists(RES):
        return None
    txt = open(RES).read()
    pat = re.compile(r'7 blue = (\w+)\s*: (\d+) fights; blue won ([\d.]+), red won ([\d.]+), both lost ([\d.]+), draws ([\d.]+)')
    found = pat.findall(txt)
    if not found:
        return None
    names = {'random': '파랑 = 무작위 행동', 'rule': '파랑 = 스모크 규칙\n(참거리로 발사)', 'tree': '파랑 = 같은 2기 BT\n(거울 대결)'}
    fig, ax = plt.subplots(figsize=(10, 4.2))
    fig.subplots_adjust(left=0.2, right=0.97, top=0.74, bottom=0.17)
    cols = [(BLUE, '파랑 승'), (RED, '빨강(BT) 승'), ('#9c9c9c', '둘 다 전멸'), ('#d9d9d9', '무승부')]
    for i, (blue, nf, bw, rw, bl, dr) in enumerate(found):
        left = 0
        for v, (c, lab) in zip(map(float, (bw, rw, bl, dr)), cols):
            ax.barh(i, v, left=left, color=c, height=0.6, edgecolor='white', linewidth=2, label=lab if i == 0 else None)
            if v >= 0.045:
                ax.text(left + v / 2, i, f'{v:.2f}', ha='center', va='center', fontsize=9,
                        color='white' if c in (BLUE, RED, '#9c9c9c') else INK)
            left += v
        ax.text(1.005, i, f'n={nf}', va='center', fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(found)), [names.get(f[0], f[0]) for f in found])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.06), ax.set_xlabel('끝난 교전 중 비율')
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=4, frameon=False, fontsize=9)
    fig.suptitle('그림 3. 학습 전 기준선: 2기 BT를 상대로 한 교전 결과', x=0.01, ha='left', fontsize=13, fontweight='bold')
    fig.text(0.01, 0.875, '512개 교전 병렬 × 600결정(초), 자동 재시작. 600초 안에 끝난 교전만 센다 (짧은 교전이 더 많이 잡힘). '
             'check_team_bt.py, seed 11', fontsize=9, color=INK2)
    out = os.path.join(FIG, 'bt2_baselines.png')
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


if __name__ == '__main__':
    os.makedirs(FIG, exist_ok=True)
    for p in (structure(), obs_map(), baselines()):
        if p:
            print(p)
