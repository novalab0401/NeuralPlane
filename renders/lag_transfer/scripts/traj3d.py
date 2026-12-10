"""
3D trajectory comparison of one BVR fight flown on two simulations (e.g. lag_f16 vs LAG-JSBSim), from BVREnv's
recorder (env.record = True, env.record_envs = [...]; the same frames acmi.py uses, every control interval, 0.2 s).

    plot_png(path, runs, title, subtitle)    static figure for reports (matplotlib)
    plot_html(path, runs, title, subtitle)   interactive figure (plotly; rotate, zoom, hover, hide one simulation)
    plot_video(path, runs, title, subtitle)  mp4 replay over time (matplotlib + ffmpeg), slowly turning camera

runs: list of dict(label=str, frames=[frames of one fight], k=index of that fight in the recorded fights), at most two.
Encoding, the same in both files:
    team (red / blue)       hue: orange / blue
    simulation (1st / 2nd)  solid line in the normal step / dashed line in a darker step; event markers filled / hollow
    events                  o start, ^ missile launch, * missile hit, x missile missed, X aircraft lost, s still flying at the end
Both files also draw the position gap between the simulations over time (per team) and the altitude over time,
since depth is hard to read in a 3D view. Horizontal axes are km north/east of LAG's battle-field centre; altitude is
km above sea level, drawn exaggerated (the fights are ~100 km wide and ~10 km tall).
"""
import numpy as np

LAUNCHED, HIT, MISS = 0, 1, 2           # MissileModel status codes
FT = 0.3048
TEAM_NAME = ('빨강', '파랑')
# [simulation][team]: first simulation the normal step, second a darker step of the same hue
LINE = (('#eb6834', '#2a78d6'), ('#a3410f', '#104281'))
SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
EVENTS = {  # name: (matplotlib marker, plotly marker, size, label)
    'start': ('o', 'circle', 7, '시작'),
    'launch': ('^', 'diamond', 8, '미사일 발사'),
    'hit': ('*', 'cross', 12, '미사일 명중'),
    'miss': ('x', 'x', 7, '미사일 빗나감'),
    'lost': ('X', 'x', 11, '기체 격추/손실'),
    'end': ('s', 'square', 6, '종료 시 생존'),
}
Z_RATIO = 0.35          # height of the 3D box relative to its widest horizontal side


def extract(run):
    """Per-team tracks (t, n km, e km, alt km, vt ft/s while alive), missile tracks and events of one run."""
    frames, k = run['frames'], run['k']
    M = len(frames[0]['m_status']) // len(frames[0]['alive'])
    out = dict(label=run['label'], t=np.array([fr['t'] for fr in frames]), teams=[], missiles=[], events=[])
    for team in range(2):
        row = 2 * k + team
        alive = np.array([bool(fr['alive'][row]) for fr in frames])
        pos = np.array([fr['pos'][row] for fr in frames]) / 1000.0              # n, e, alt (km)
        vt = np.array([float(fr['vt'][row]) for fr in frames])
        pos[~alive] = np.nan
        out['teams'].append(dict(pos=pos, vt=vt, alive=alive))
        out['events'].append(('start', team, pos[0], out['t'][0], ''))
        if not alive.all():
            last = np.flatnonzero(alive)[-1]
            out['events'].append(('lost', team, pos[last], out['t'][last + 1], ''))
        else:
            out['events'].append(('end', team, pos[-1], out['t'][-1], ''))
        for j in range(M):
            slot = row * M + j
            st = np.array([int(fr['m_status'][slot]) for fr in frames])
            mp = np.array([fr['m_pos'][slot] for fr in frames]) / 1000.0
            flying = st == LAUNCHED
            if not flying.any():
                continue
            first, last = np.flatnonzero(flying)[0], np.flatnonzero(flying)[-1]
            track = np.where(flying[:, None], mp, np.nan)
            out['missiles'].append(dict(team=team, j=j, pos=track))
            out['events'].append(('launch', team, mp[first], out['t'][first], f'{j + 1}번'))
            if last + 1 < len(st):
                kind = 'hit' if st[last + 1] == HIT else 'miss'
                out['events'].append((kind, team, mp[last], out['t'][last + 1], f'{j + 1}번'))
    return out


def gap_km(a, b):
    """Distance between the simulations' aircraft (per team) at the frames both have and both are alive in."""
    ta = {round(t, 3): i for i, t in enumerate(a['t'])}
    pairs = [(ta[round(t, 3)], i) for i, t in enumerate(b['t']) if round(t, 3) in ta]
    ia, ib = (np.array(x) for x in zip(*pairs))
    t = a['t'][ia]
    return t, [np.linalg.norm(a['teams'][s]['pos'][ia] - b['teams'][s]['pos'][ib], axis=-1) for s in range(2)]


def _box(data):
    pts = np.concatenate([tm['pos'] for d in data for tm in d['teams']] +
                         [m['pos'] for d in data for m in d['missiles']] or [np.zeros((1, 3))])
    lo, hi = np.nanmin(pts, 0), np.nanmax(pts, 0)
    pad = 0.04 * (hi - lo).max()
    lo, hi = lo - pad, hi + pad
    lo[2] = max(0.0, lo[2] - pad)
    return lo, hi


def plot_png(path, runs, title, subtitle=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    data = [extract(r) for r in runs]
    lo, hi = _box(data)
    fig = plt.figure(figsize=(16, 9), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2, width_ratios=(1.75, 1), hspace=0.32, wspace=0.04, left=0.0, right=0.98, top=0.88, bottom=0.13)
    ax = fig.add_subplot(gs[:, 0], projection='3d', computed_zorder=False)
    ax.set_facecolor(SURFACE)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.set_pane_color((0.99, 0.99, 0.985, 1.0))
        pane._axinfo['grid'].update(color=GRID, linewidth=0.6)
        pane.line.set_color(AXIS)
    floor = lo[2]
    for si, d in enumerate(data):
        dash = '-' if si == 0 else (0, (4, 2.5))
        for team, tm in enumerate(d['teams']):
            n, e, z = tm['pos'].T
            ax.plot(e, n, np.full_like(z, floor), color=GRID, linewidth=1.2, zorder=1)          # ground shadow
            ax.plot(e, n, z, color=LINE[si][team], linestyle=dash, linewidth=2.0 if si == 0 else 1.6, zorder=3 + si)
        for m in d['missiles']:
            n, e, z = m['pos'].T
            ax.plot(e, n, z, color=LINE[si][m['team']], linestyle='-' if si == 0 else (0, (2, 2)), linewidth=0.9,
                    alpha=0.85, zorder=2 + si)
        for kind, team, p, t, _ in d['events']:
            mk, _, size, _ = EVENTS[kind]
            c = LINE[si][team]
            big = 1.6 if kind in ('hit', 'lost') else 1.0
            if mk == 'x':       # unfilled marker: colour only, thinner for the second simulation
                ax.scatter(p[1], p[0], p[2], marker=mk, s=size ** 2 * big, color=c, linewidths=1.8 if si == 0 else 1.1,
                           depthshade=False, zorder=6 + si)
            else:               # first simulation filled, second hollow
                ax.scatter(p[1], p[0], p[2], marker=mk, s=size ** 2 * big, facecolors=c if si == 0 else SURFACE,
                           edgecolors=c, linewidths=1.4, depthshade=False, zorder=6 + si)
    ax.set_xlim(lo[1], hi[1])
    ax.set_ylim(lo[0], hi[0])
    ax.set_zlim(lo[2], hi[2])
    span = hi - lo
    ax.set_box_aspect((span[1], span[0], Z_RATIO * span[:2].max()), zoom=1.3)
    ax.view_init(elev=24, azim=-58)
    ax.set_xlabel('동쪽 (km)', color=INK2, fontsize=9, labelpad=6)
    ax.set_ylabel('북쪽 (km)', color=INK2, fontsize=9, labelpad=6)
    ax.set_zlabel('고도 (km, 수직 과장)', color=INK2, fontsize=9, labelpad=4)
    ax.tick_params(colors=MUTED, labelsize=8)

    t, gaps = gap_km(*data) if len(data) == 2 else (None, None)
    axg, axa = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    for a2 in (axg, axa):
        a2.set_facecolor(SURFACE)
        a2.grid(color=GRID, linewidth=0.8)
        a2.tick_params(colors=MUTED, labelsize=8, length=0)
        for side in ('top', 'right', 'left'):
            a2.spines[side].set_visible(False)
        a2.spines['bottom'].set_color(AXIS)
    if gaps is not None:
        for team in range(2):
            axg.plot(t, gaps[team] * 1000, color=LINE[0][team], linewidth=2, label=f'{TEAM_NAME[team]}기')
            ok = ~np.isnan(gaps[team])
            if ok.any():
                i = np.flatnonzero(ok)[-1]
                axg.annotate(f'{gaps[team][i] * 1000:.0f} m', (t[i], gaps[team][i] * 1000), xytext=(4, 0),
                             textcoords='offset points', fontsize=8, color=INK2, va='center')
        axg.set_ylim(bottom=0)
        axg.legend(fontsize=8, frameon=False, labelcolor=INK2, loc='upper left')
    axg.set_title(f"같은 기체의 두 시뮬레이션 간 위치 차이 (m)", loc='left', fontsize=10, color=INK, fontweight='bold')
    axg.set_xlabel('시간 (s)', fontsize=8.5, color=INK2)
    for si, d in enumerate(data):
        for team, tm in enumerate(d['teams']):
            axa.plot(d['t'], tm['pos'][:, 2], color=LINE[si][team], linestyle='-' if si == 0 else (0, (4, 2.5)),
                     linewidth=2.0 if si == 0 else 1.6)
    axa.set_title('고도 (km)', loc='left', fontsize=10, color=INK, fontweight='bold')
    axa.set_xlabel('시간 (s)', fontsize=8.5, color=INK2)

    handles = []
    for si, d in enumerate(data):
        for team in range(2):
            handles.append(Line2D([], [], color=LINE[si][team], linestyle='-' if si == 0 else (0, (4, 2.5)),
                                  linewidth=2.0, label=f"{TEAM_NAME[team]} · {d['label']}"))
    for kind, (mk, _, size, label) in EVENTS.items():
        handles.append(Line2D([], [], color=INK2, marker=mk, linestyle='none', markersize=size * 0.9, label=label))
    handles.append(Line2D([], [], color=INK2, marker='o', linestyle='none', markersize=6, markerfacecolor=SURFACE,
                          label=f"속이 빈 표식 = {data[-1]['label']}"))
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.012, 0.015), ncol=6, fontsize=8.5, frameon=False,
               labelcolor=INK2, handlelength=2.6, columnspacing=1.6)
    fig.text(0.012, 0.955, title, fontsize=13, color=INK, fontweight='bold', ha='left')
    if subtitle:
        fig.text(0.012, 0.92, subtitle, fontsize=9.5, color=INK2, ha='left')
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_html(path, runs, title, subtitle=''):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    data = [extract(r) for r in runs]
    lo, hi = _box(data)
    fig = make_subplots(rows=2, cols=2, column_widths=(0.64, 0.36), horizontal_spacing=0.06, vertical_spacing=0.16,
                        specs=[[{'type': 'scene', 'rowspan': 2}, {'type': 'xy'}], [None, {'type': 'xy'}]],
                        subplot_titles=('', '같은 기체의 두 시뮬레이션 간 위치 차이 (m)', '고도 (km)'))
    dash = ('solid', 'dash')
    for si, d in enumerate(data):
        grp = dict(legendgroup=d['label'], legendgrouptitle_text=d['label'])
        for team, tm in enumerate(d['teams']):
            n, e, z = tm['pos'].T
            cd = np.stack([d['t'], z * 1000 / FT, tm['vt'] * FT * 3.6 / 1.852], -1)
            fig.add_trace(go.Scatter3d(
                x=e, y=n, z=z, mode='lines', name=f"{TEAM_NAME[team]}기 ({'실선' if si == 0 else '점선'})",
                line=dict(color=LINE[si][team], width=5 if si == 0 else 4, dash=dash[si]), customdata=cd,
                hovertemplate=f"<b>{d['label']} · {TEAM_NAME[team]}기</b><br>t %{{customdata[0]:.1f}} s<br>"
                              "고도 %{customdata[1]:,.0f} ft<br>속도 %{customdata[2]:.0f} kt<br>"
                              "북 %{y:.2f} km, 동 %{x:.2f} km<extra></extra>", **grp), row=1, col=1)
            fig.add_trace(go.Scatter(
                x=d['t'], y=z, mode='lines', line=dict(color=LINE[si][team], width=2, dash=dash[si]), showlegend=False,
                hovertemplate=f"{d['label']} · {TEAM_NAME[team]}기 %{{y:.2f}} km<extra></extra>", **grp), row=2, col=2)
        for m in d['missiles']:
            n, e, z = m['pos'].T
            fig.add_trace(go.Scatter3d(
                x=e, y=n, z=z, mode='lines', name=f"{TEAM_NAME[m['team']]}기 미사일 {m['j'] + 1}번",
                line=dict(color=LINE[si][m['team']], width=2, dash=dash[si]), showlegend=False,
                hovertemplate=f"{d['label']} · {TEAM_NAME[m['team']]}기 미사일 {m['j'] + 1}번<extra></extra>", **grp),
                row=1, col=1)
        for kind in EVENTS:
            ev = [x for x in d['events'] if x[0] == kind]
            if not ev:
                continue
            _, mk, size, label = EVENTS[kind]
            p = np.array([x[2] for x in ev])
            colors = [LINE[si][x[1]] for x in ev]
            text = [f"<b>{d['label']} · {TEAM_NAME[x[1]]}기 {x[4]} {label}</b><br>t {x[3]:.1f} s, 고도 {x[2][2]:.2f} km"
                    for x in ev]
            fig.add_trace(go.Scatter3d(
                x=p[:, 1], y=p[:, 0], z=p[:, 2], mode='markers', name=label, text=text, hovertemplate='%{text}<extra></extra>',
                # first simulation filled, second hollow (x and cross have no hollow form: drawn smaller instead)
                marker=dict(symbol=mk if si == 0 or mk in ('cross', 'x') else mk + '-open',
                            size=size * (0.6 if mk not in ('cross', 'x') else 0.4 if si == 0 else 0.3), color=colors,
                            opacity=1.0 if si == 0 else 0.85), **grp), row=1, col=1)
    if len(data) == 2:
        t, gaps = gap_km(*data)
        for team in range(2):
            fig.add_trace(go.Scatter(x=t, y=gaps[team] * 1000, mode='lines', line=dict(color=LINE[0][team], width=2),
                                     name=f'{TEAM_NAME[team]}기 위치 차이', legendgroup='gap',
                                     legendgrouptitle_text='두 시뮬 간 차이',
                                     hovertemplate=f'{TEAM_NAME[team]}기 %{{y:.0f}} m<extra></extra>'), row=1, col=2)
    span = hi - lo
    w = span[:2].max()
    axis = dict(backgroundcolor=SURFACE, gridcolor=GRID, zerolinecolor=AXIS, color=INK2, showspikes=False)
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>" + (f"<br><span style='font-size:13px;color:{INK2}'>{subtitle}</span>" if subtitle else ''),
                   x=0.01, font=dict(size=17, color=INK)),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, font=dict(family='Noto Sans CJK KR, Noto Sans KR, sans-serif', color=INK2),
        height=820, margin=dict(l=10, r=20, t=90, b=10), hovermode='closest',
        legend=dict(groupclick='togglegroup', font=dict(size=11), itemsizing='constant'),
        scene=dict(xaxis=dict(title='동쪽 (km)', range=(lo[1], hi[1]), **axis),
                   yaxis=dict(title='북쪽 (km)', range=(lo[0], hi[0]), **axis),
                   zaxis=dict(title='고도 (km, 수직 과장)', range=(lo[2], hi[2]), **axis),
                   aspectmode='manual', aspectratio=dict(x=span[1] / w, y=span[0] / w, z=Z_RATIO),
                   camera=dict(eye=dict(x=-0.95, y=-1.3, z=0.7))))
    for r in (1, 2):
        fig.update_xaxes(title_text='시간 (s)', gridcolor=GRID, linecolor=AXIS, row=r, col=2)
        fig.update_yaxes(gridcolor=GRID, zeroline=False, row=r, col=2)
    fig.update_yaxes(rangemode='tozero', row=1, col=2)
    # plotly.js goes once into the same folder (plotly.min.js), so every html file works offline and stays small
    fig.write_html(path, include_plotlyjs='directory', full_html=True)
    return path


def plot_video(path, runs, title, subtitle='', speed=10.0, fps=25, rotate_deg=50.0):
    """
    mp4 of the fight replayed over time (speed x real time): both simulations' aircraft and missiles move in the 3D
    view with their tracks so far, events appear when they happen (and are listed bottom left), the camera turns
    slowly (rotate_deg over the video) so depth reads, and the right panels draw the position gap and the altitude up
    to the current time. Aircraft heads: first simulation a filled dot, second a ring around it, so a dot centred in
    its ring means the two simulations agree at that moment.
    """
    import os
    import shutil
    import sys
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.lines import Line2D

    # H.264 (plays in browsers / VSCode) needs libx264: imageio-ffmpeg's bundled ffmpeg has it; otherwise MPEG-4 part 2
    try:
        import imageio_ffmpeg
        plt.rcParams['animation.ffmpeg_path'], codec = imageio_ffmpeg.get_ffmpeg_exe(), 'libx264'
    except ImportError:
        ff = os.path.join(os.path.dirname(sys.executable), 'ffmpeg')
        plt.rcParams['animation.ffmpeg_path'] = ff if os.path.exists(ff) else (shutil.which('ffmpeg') or 'ffmpeg')
        codec = 'mpeg4'
    data = [extract(r) for r in runs]
    lo, hi = _box(data)
    span = hi - lo
    t_end = max(d['t'][-1] for d in data)
    step = speed / fps                                       # simulated seconds per video frame
    times = list(np.arange(step, t_end + step / 2, step)) + [t_end] * int(2 * fps)       # hold the end 2 s
    gap_t, gaps = gap_km(*data) if len(data) == 2 else (None, None)

    fig = plt.figure(figsize=(12.8, 7.2), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2, width_ratios=(1.6, 1), hspace=0.42, wspace=0.12, left=0.0, right=0.975, top=0.86, bottom=0.27)
    ax = fig.add_subplot(gs[:, 0], projection='3d', computed_zorder=False)
    ax.set_facecolor(SURFACE)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.set_pane_color((0.99, 0.99, 0.985, 1.0))
        pane._axinfo['grid'].update(color=GRID, linewidth=0.6)
        pane.line.set_color(AXIS)
    ax.set_xlim(lo[1], hi[1])
    ax.set_ylim(lo[0], hi[0])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect((span[1], span[0], Z_RATIO * span[:2].max()), zoom=1.25)
    ax.set_xlabel('동쪽 (km)', color=INK2, fontsize=8, labelpad=4)
    ax.set_ylabel('북쪽 (km)', color=INK2, fontsize=8, labelpad=4)
    ax.set_zlabel('고도 (km)', color=INK2, fontsize=8, labelpad=2)
    ax.tick_params(colors=MUTED, labelsize=7)
    dash = ('-', (0, (4, 2.5)))

    art = []            # per simulation: aircraft (trail, shadow, head), missiles (trail, head), events (marker)
    for si, d in enumerate(data):
        a = dict(teams=[], missiles=[], events=[])
        for team in range(2):
            c = LINE[si][team]
            trail, = ax.plot([], [], [], color=c, linestyle=dash[si], linewidth=2.0 if si == 0 else 1.5, zorder=3 + si)
            shadow, = ax.plot([], [], [], color=GRID, linewidth=1.1, zorder=1)
            head, = ax.plot([], [], [], linestyle='none', marker='o', markersize=7 if si == 0 else 13,
                            markerfacecolor=c if si == 0 else 'none', markeredgecolor=c, markeredgewidth=1.8, zorder=8 + si)
            a['teams'].append((trail, shadow, head))
        for m in d['missiles']:
            c = LINE[si][m['team']]
            trail, = ax.plot([], [], [], color=c, linestyle='-' if si == 0 else (0, (2, 2)), linewidth=0.9, zorder=2 + si)
            head, = ax.plot([], [], [], linestyle='none', marker='>', markersize=5, color=c, zorder=7 + si)
            a['missiles'].append((m, trail, head))
        for kind, team, p, t, _ in d['events']:
            if kind == 'start':
                continue
            mk, _, size, _ = EVENTS[kind]
            c = LINE[si][team]
            big = 1.3 if kind in ('hit', 'lost') else 0.9
            if mk == 'x':
                e, = ax.plot([p[1]], [p[0]], [p[2]], linestyle='none', marker=mk, markersize=size * big, color=c,
                             markeredgewidth=1.8 if si == 0 else 1.1, zorder=9)
            else:
                e, = ax.plot([p[1]], [p[0]], [p[2]], linestyle='none', marker=mk, markersize=size * big,
                             markerfacecolor=c if si == 0 else SURFACE, markeredgecolor=c, markeredgewidth=1.3, zorder=9)
            e.set_visible(False)
            a['events'].append((t, e))
        art.append(a)

    axg, axa = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    for a2 in (axg, axa):
        a2.set_facecolor(SURFACE)
        a2.grid(color=GRID, linewidth=0.8)
        a2.tick_params(colors=MUTED, labelsize=7.5, length=0)
        for side in ('top', 'right', 'left'):
            a2.spines[side].set_visible(False)
        a2.spines['bottom'].set_color(AXIS)
        a2.set_xlim(0, t_end)
        a2.set_xlabel('시간 (s)', fontsize=8, color=INK2)
    axg.set_title('같은 기체의 두 시뮬레이션 간 위치 차이 (m)', loc='left', fontsize=9.5, color=INK, fontweight='bold')
    axa.set_title('고도 (km)', loc='left', fontsize=9.5, color=INK, fontweight='bold')
    gap_lines = []
    if gaps is not None:
        top = max(np.nanmax(g) * 1000 if np.isfinite(g).any() else 0 for g in gaps)
        axg.set_ylim(0, max(top * 1.1, 10))
        for team in range(2):
            ln, = axg.plot([], [], color=LINE[0][team], linewidth=2, label=f'{TEAM_NAME[team]}기')
            gap_lines.append(ln)
        axg.legend(fontsize=7.5, frameon=False, labelcolor=INK2, loc='upper left')
        gap_text = axg.text(0.99, 0.95, '', transform=axg.transAxes, ha='right', va='top', fontsize=8.5, color=INK2)
    zs = np.concatenate([tm['pos'][:, 2] for d in data for tm in d['teams']])
    axa.set_ylim(np.nanmin(zs) - 0.2, np.nanmax(zs) + 0.2)
    alt_lines = [[axa.plot([], [], color=LINE[si][team], linestyle=dash[si], linewidth=1.8 if si == 0 else 1.5)[0]
                  for team in range(2)] for si in range(len(data))]
    cursors = [a2.axvline(0, color=AXIS, linewidth=1) for a2 in (axg, axa)]

    handles = [Line2D([], [], color=LINE[si][team], linestyle=dash[si], linewidth=2, label=f"{TEAM_NAME[team]} · {d['label']}")
               for si, d in enumerate(data) for team in range(2)]
    handles += [Line2D([], [], color=INK2, marker='o', linestyle='none', markersize=6, label=f"{data[0]['label']} 현재 위치"),
                Line2D([], [], color=INK2, marker='o', linestyle='none', markersize=11, markerfacecolor='none',
                       label=f"{data[-1]['label']} 현재 위치")]
    handles += [Line2D([], [], color=INK2, marker=EVENTS[k][0], linestyle='none', markersize=6, label=EVENTS[k][3])
                for k in ('launch', 'hit', 'miss', 'lost')]
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.01, 0.01), ncol=4, fontsize=7.5, frameon=False,
               labelcolor=INK2, handlelength=2.4, columnspacing=1.3)
    fig.text(0.012, 0.955, title, fontsize=12, color=INK, fontweight='bold', ha='left')
    if subtitle:
        fig.text(0.012, 0.92, subtitle, fontsize=8.5, color=INK2, ha='left')
    clock = fig.text(0.012, 0.875, '', fontsize=11, color=INK, ha='left', fontweight='bold')
    fig.text(0.6, 0.175, '최근 사건', fontsize=8.5, color=INK, ha='left', va='top', fontweight='bold')
    log = fig.text(0.6, 0.145, '', fontsize=7.5, color=INK2, ha='left', va='top', linespacing=1.45)
    names = {'launch': '미사일 발사', 'hit': '미사일 명중', 'miss': '미사일 빗나감', 'lost': '기체 손실'}
    all_events = sorted((t, d['label'], TEAM_NAME[team], extra, kind) for d in data
                        for kind, team, p, t, extra in d['events'] if kind in names)

    writer = FFMpegWriter(fps=fps, bitrate=6000, codec=codec, extra_args=['-pix_fmt', 'yuv420p'])
    with writer.saving(fig, path, dpi=150):
        for fi, now in enumerate(times):
            for si, d in enumerate(data):
                i = int(np.searchsorted(d['t'], now + 1e-6))        # frames up to now
                for team, (trail, shadow, head) in enumerate(art[si]['teams']):
                    p = d['teams'][team]['pos'][:i]
                    trail.set_data_3d(p[:, 1], p[:, 0], p[:, 2])
                    shadow.set_data_3d(p[:, 1], p[:, 0], np.full(len(p), lo[2]))
                    ok = np.flatnonzero(np.isfinite(p[:, 0]))
                    alive_now = i > 0 and np.isfinite(p[-1, 0])
                    q = p[ok[-1:]] if alive_now else np.zeros((0, 3))
                    head.set_data_3d(q[:, 1], q[:, 0], q[:, 2])
                    alt_lines[si][team].set_data(d['t'][:i], p[:, 2])
                for m, trail, head in art[si]['missiles']:
                    p = m['pos'][:i]
                    trail.set_data_3d(p[:, 1], p[:, 0], p[:, 2])
                    q = p[-1:] if i > 0 and np.isfinite(p[-1, 0]) else np.zeros((0, 3))
                    head.set_data_3d(q[:, 1], q[:, 0], q[:, 2])
                for t, e in art[si]['events']:
                    e.set_visible(t <= now + 1e-6)
            if gaps is not None:
                j = int(np.searchsorted(gap_t, now + 1e-6))
                for team in range(2):
                    gap_lines[team].set_data(gap_t[:j], gaps[team][:j] * 1000)
                cur = [gaps[team][j - 1] * 1000 for team in range(2)] if j else [0, 0]
                gap_text.set_text('지금: ' + ', '.join(f'{TEAM_NAME[s]} {c:.0f} m' for s, c in enumerate(cur) if np.isfinite(c)))
            for cu in cursors:
                cu.set_xdata([now, now])
            clock.set_text(f't = {now:5.1f} s   ({speed:g}배속, 3D 고도축 과장)')
            recent = [e for e in all_events if e[0] <= now + 1e-6][-5:]
            log.set_text('\n'.join(f"{t:6.1f} s  [{lab}] {tm}기 {extra} {names[k]}".replace('  ', ' ') for t, lab, tm, extra, k in recent))
            ax.view_init(elev=24, azim=-58 + rotate_deg * min(fi / max(len(times) - 1, 1), 1.0))
            writer.grab_frame(facecolor=SURFACE)
    plt.close(fig)
    return path
