"""
Tacview (.acmi, text format 2.2) export of BVREnv fights, for one simulation or several overlaid in one file.

Positions come from BVREnv's recorder (env.record = True, env.record_envs = [...]): north/east (ft) of LAG's
battle-field centre and altitude ASL, turned into latitude/longitude around LAG's origin (60 N, 120 E) with pymap3d,
the same conversion LAG's own Tacview output uses, so files line up with LAG recordings.

Each run is written under its own object ids, colours and call signs:
    run 0: aircraft 101 (red) 102 (blue), missiles 110.., explosions 140..   colours Red / Blue
    run 1: aircraft 201 (red) 202 (blue), missiles 210.., explosions 240..   colours Orange / Violet
so the same fight from two simulations overlays, and either can be hidden by colour or call sign in Tacview.
"""
import numpy as np
import pymap3d

LAG_LAT, LAG_LON = 60.0, 120.0
FT = 0.3048
COLORS = [('Red', 'Blue'), ('Orange', 'Violet'), ('Yellow', 'Green')]
LAUNCHED, HIT, MISS = 0, 1, 2           # MissileModel status codes


def cut_first_fight(trace, k):
    """Frames of recorded fight k up to the end of its first fight (BVREnv restarts a fight in place when it ends)."""
    out, top = [], -1.0
    for fr in trace:
        ft = float(fr['fight_t'][k])
        if ft < top:
            break
        top = max(top, ft)
        out.append(fr)
    return out


def _geo(n_m, e_m):
    lat, lon, _ = pymap3d.ned2geodetic(n_m, e_m, 0.0, LAG_LAT, LAG_LON, 0.0)
    return lat, lon


def write(path, runs, title='', comments=''):
    """
    runs: list of dict(label=str, frames=[frames of one fight], k=index of that fight in the recorded fights).
    Frames of all runs share one clock (the control interval, 0.2 s); a run that ends earlier just stops.
    """
    lines = ['FileType=text/acmi/tacview', 'FileVersion=2.2', '0,ReferenceTime=2026-01-01T00:00:00Z',
             f'0,Title={title}', f'0,Comments={comments}']
    state = [dict(alive={}, mstat={}, expl=[]) for _ in runs]
    times = sorted({round(fr['t'], 3) for r in runs for fr in r['frames']})
    by_t = [{round(fr['t'], 3): fr for fr in r['frames']} for r in runs]
    for t in times:
        lines.append(f'#{t:.2f}')
        for ri, r in enumerate(runs):
            fr = by_t[ri].get(t)
            if fr is None:
                continue
            k, base, label, (c_red, c_blue) = r['k'], 0x100 * (ri + 1), r['label'], COLORS[ri % len(COLORS)]
            for xid in state[ri]['expl']:          # explosions last one frame
                lines.append(f"-{xid:x}")
            state[ri]['expl'] = []
            rows = (2 * k, 2 * k + 1)
            M = len(fr['m_status']) // len(fr['alive'])
            ids = [base + 1, base + 2]
            for team, row in enumerate(rows):
                uid = ids[team]
                color = c_red if team == 0 else c_blue
                side = 'Red' if team == 0 else 'Blue'
                was = state[ri]['alive'].get(uid, None)
                if fr['alive'][row]:
                    lat, lon = _geo(fr['ned_ft'][row][0] * FT, fr['ned_ft'][row][1] * FT)
                    roll, pitch, yaw = np.degrees(fr['att'][row])
                    lock = f"LockedTarget={ids[1 - team]:x}" if fr['lock'][row] else 'LockedTarget='
                    state[ri][('pos', uid)] = (lon, lat, fr['alt_ft'][row] * FT)
                    lines.append(f"{uid:x},T={lon:.7f}|{lat:.7f}|{fr['alt_ft'][row] * FT:.1f}|{roll:.2f}|{pitch:.2f}|{yaw:.2f},"
                                 f"Type=Air+FixedWing,Name=F-16C,CallSign={side} {label},Pilot={label},Group={label},"
                                 f"Coalition={side},Color={color},AOA={np.degrees(fr['aoa'][row]):.1f},"
                                 f"TAS={fr['vt'][row] * FT:.1f},{lock}")
                elif was:
                    # lost this frame: explosion where it was, a Destroyed event, and the aircraft removed
                    lon, lat, alt = state[ri][('pos', uid)]
                    xid = base + 0x60 + team
                    lines.append(f"{xid:x},T={lon:.7f}|{lat:.7f}|{alt:.1f},Type=Misc+Explosion,Color={color},Radius=60")
                    state[ri]['expl'].append(xid)
                    lines.append(f"0,Event=Destroyed|{uid:x}|")
                    lines.append(f"0,Event=Message|{uid:x}|{side} {label} lost")
                    lines.append(f"-{uid:x}")
                state[ri]['alive'][uid] = bool(fr['alive'][row])
                for j in range(M):
                    slot = row * M + j
                    mid = base + 0x10 + team * M + j
                    st = int(fr['m_status'][slot])
                    prev = state[ri]['mstat'].get(mid, -1)
                    if st == LAUNCHED:
                        n, e, up = fr['m_pos'][slot]
                        lat, lon = _geo(n, e)
                        if prev != LAUNCHED:
                            lines.append(f"0,Event=Message|{uid:x}|{side} {label} launch {j + 1}")
                        lines.append(f"{mid:x},T={lon:.7f}|{lat:.7f}|{up:.1f},Type=Weapon+Missile,Name=AIM-120C,"
                                     f"Parent={uid:x},Coalition={side},Color={color},TAS={fr['m_speed'][slot]:.0f},"
                                     f"Label={'seeker on' if fr['m_seeker'][slot] else ''}")
                    elif prev == LAUNCHED:
                        n, e, up = state[ri].get(('mpos', mid), (0.0, 0.0, 0.0))
                        if st == HIT:
                            lat, lon = _geo(n, e)
                            xid = base + 0x40 + team * M + j
                            lines.append(f"{xid:x},T={lon:.7f}|{lat:.7f}|{up:.1f},Type=Misc+Explosion,Color={color},Radius=30")
                            state[ri]['expl'].append(xid)
                            lines.append(f"0,Event=Message|{mid:x}|{side} {label} missile {j + 1} hit")
                        else:
                            lines.append(f"0,Event=Message|{mid:x}|{side} {label} missile {j + 1} missed")
                        lines.append(f"-{mid:x}")
                    if st == LAUNCHED:
                        state[ri][('mpos', mid)] = tuple(fr['m_pos'][slot])
                    state[ri]['mstat'][mid] = st
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return path
