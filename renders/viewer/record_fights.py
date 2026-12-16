"""
Record BVR fights for the browser replay viewer (renders/viewer/index.html), 2026-12-16.

Red rows of every fight are flown by --red, blue rows by --blue (as scripts/crossplay.py: deterministic policies, no
observation noise). The env is wrapped at every simulation step (env._sim_step, the env code is not changed) and a
frame is kept every `stride` steps (20 Hz on lag_f16's 1/60 s step). Every fight is cut at its first ending (the env
restarts finished fights inside step()), then written as one JSON file the viewer loads:

    fights/<run>/fight_<k>.json   aircraft paths and attitude, missiles, the decision of every second, events
    fights/<run>/run.json         what was run and a one-line summary per fight
    fights/index.json             every run.json in fights/, rebuilt after each recording

Pilots: <exp>/<episode> (a trained policy in scripts/runs), bt (behaviour tree; the config must have
scripted_pilot: bt), rule.

usage (from the repository root, Neuralplane conda env):
    python renders/viewer/record_fights.py --red bvr_r4_slfire_bt7/40 --blue bvr_attack_bt/49 --fights 24
    python renders/viewer/record_fights.py --red bvr_r4_slfire_bt7/40 --blue bt --fights 12
"""
import argparse
import datetime
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)
from envs.bvr_env import BVREnv, _ControlPolicyArgs  # noqa: E402
from algorithms.ppo.ppo_actor import PPOActor  # noqa: E402

FIGHTS_DIR = os.path.join(HERE, 'fights')
FT = 0.3048
OUTCOME = {1: 'red', 2: 'blue', 3: 'both_lost', 4: 'draw'}
MISS_REASON = {2: '비행 시간 초과', 3: '속도 부족 (Mach 0.8 미만)', 4: '표적에서 멀어짐 (5초 연속)', 5: '표적이 이미 격추됨',
               6: '지면 충돌'}


def short(spec):
    return spec.replace('bvr_', '').replace('_slfire', '-SL')


def load_actor(spec, env, device):
    exp, ep = spec.split('/')
    runs = sorted(glob.glob(f'{ROOT}/scripts/runs/*_BVR_*_ppo_{exp}'))
    assert runs, f'no run for {exp} in scripts/runs'
    path = f'{runs[-1]}/episode_{ep}/actor_latest.pt'
    actor = PPOActor(_ControlPolicyArgs(), env.observation_space, env.action_space, device=device)
    actor.load_state_dict(torch.load(path, map_location=device))
    actor.eval()
    return actor, path


def r(x, nd):
    """Round a numpy array to nd decimals and return a plain list (small JSON)."""
    a = np.round(np.asarray(x, dtype=np.float64), nd)
    return a.astype(int).tolist() if nd == 0 else a.tolist()


def fix_causes(fight, limits=None):
    """Decide how each lost aircraft was lost from the recorded tracks.

    env.cause is read after env.step, when a finished fight may already be reset, so it can come back 0.
    A hit by an enemy missile at the moment of loss means shot down; otherwise the aircraft left the flight
    envelope, and the last frame says which limit (altitude, speed, load) was crossed."""
    lim = dict(altitude_limit=5000.0, min_fps=300.0, max_fps=900.0, accel_g=434.0 / 32.174)
    lim.update(limits or {})
    hz = fight['meta']['hz']
    for s, ac in fight['aircraft'].items():
        if ac['lost_t'] is None:
            ac['lost_cause'], ac['lost_detail'] = None, None
            continue
        hit = any(m['target'] == s and m['result'] == 'hit' and abs(m['end_t'] - ac['lost_t']) <= 2.0 / hz
                  for m in fight['missiles'])
        if hit:
            ac['lost_cause'], ac['lost_detail'] = 'shot_down', '적 미사일에 격추'
            continue
        i = min(int(round(ac['lost_t'] * hz)), len(ac['u']) - 1)
        alt_ft, fps, nz = ac['u'][i] / FT, ac['spd'][i] / FT, abs(ac['nz'][i])
        if alt_ft < lim['altitude_limit'] + 50:
            why = f"최저 고도 {lim['altitude_limit']:,.0f} ft 아래로 내려감"
        elif fps <= lim['min_fps'] + 5:
            why = f"속도가 {lim['min_fps']:.0f} ft/s 이하로 떨어짐"
        elif fps >= lim['max_fps'] - 5:
            why = f"속도가 {lim['max_fps']:.0f} ft/s 이상으로 올라감"
        elif nz >= lim['accel_g'] - 1:
            why = f"가속도 {lim['accel_g']:.1f} g 초과"
        else:
            why = '받음각·옆미끄럼 한계 또는 수치 이상'
        ac['lost_cause'], ac['lost_detail'] = 'flight_limits', '비행 한계 이탈 — ' + why
    for e in fight['events']:
        if e['kind'] == 'lost':
            e['text'] = f"{e['side'].upper()} {fight['aircraft'][e['side']]['lost_detail']}"
    return fight


def build_index():
    runs = []
    for f in sorted(glob.glob(os.path.join(FIGHTS_DIR, '*', 'run.json'))):
        with open(f) as fh:
            runs.append(json.load(fh))
    runs.sort(key=lambda x: x.get('created', ''), reverse=True)
    with open(os.path.join(FIGHTS_DIR, 'index.json'), 'w') as fh:
        json.dump({'runs': runs}, fh, ensure_ascii=False, indent=1)
    return len(runs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--red', required=True)
    p.add_argument('--blue', required=True)
    p.add_argument('--fights', type=int, default=24)
    p.add_argument('--seed', type=int, default=23)
    p.add_argument('--config', default='bvr_attack_bt')
    p.add_argument('--set', nargs='*', default=['opponent=self', 'missiles=[4,4]'])
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--hz', type=float, default=20.0, help='frames kept per second of flight')
    p.add_argument('--name', default=None, help='run folder name (default: red_vs_blue_seed<seed>)')
    args = p.parse_args()
    overrides = {k: yaml.safe_load(v) for k, v in (a.split('=', 1) for a in args.set)}

    name = args.name or f"{short(args.red).replace('/', '-')}_vs_{short(args.blue).replace('/', '-')}_seed{args.seed}"
    out_dir = os.path.join(FIGHTS_DIR, name)
    if os.path.exists(os.path.join(out_dir, 'run.json')):
        print('already recorded:', out_dir, '(delete the folder or pass --name to record again)')
        return
    os.makedirs(out_dir, exist_ok=True)

    dev = torch.device(args.device)
    E = args.fights
    env = BVREnv(num_envs=E, config=args.config, random_seed=args.seed, device=args.device, overrides=overrides)
    assert env.opponent == 'self', 'needs opponent: self (both aircraft flown by the given pilots)'
    env.reset()
    n, M, cfg = env.n, env.M, env.config
    red_rows = torch.arange(0, n, 2, device=dev)
    blue_rows = torch.arange(1, n, 2, device=dev)

    pilots = {}
    for side, spec, rows in (('red', args.red, red_rows), ('blue', args.blue, blue_rows)):
        if '/' in spec:
            actor, path = load_actor(spec, env, dev)
            pilots[side] = dict(kind='policy', actor=actor, rows=rows, rnn=torch.zeros((len(rows), 1, 128), device=dev), path=path)
            print(f'{side}: {spec}  {path}')
        else:
            assert spec in ('bt', 'rule'), spec
            if spec == 'bt':
                assert env.bt is not None, 'pilot bt needs scripted_pilot: bt in the config'
            pilots[side] = dict(kind=spec, rows=rows)
            print(f'{side}: {spec}')

    stride = max(1, round(1.0 / (args.hz * env.dt)))
    hz = 1.0 / (stride * env.dt)
    m, ms = env.model, env.missiles
    bus = getattr(getattr(m, 'sim', None), 'bus', None)
    frames = {k: [] for k in ('pos', 'att', 'vt', 'aoa', 'nz', 'alive', 'mpos', 'mspd', 'mstat', 'seek', 'mreason')}
    count = [0]

    def capture():
        c = lambda x: x.detach().cpu().numpy()
        frames['pos'].append(c(env._pos_si()).astype(np.float32))          # north, east, altitude [m]
        frames['att'].append(c(m.s[:, 3:6]).astype(np.float32))            # roll, pitch, yaw [rad]
        frames['vt'].append(c(m.s[:, 6] * FT).astype(np.float32))          # true airspeed [m/s]
        frames['aoa'].append(c(m.s[:, 7]).astype(np.float32))
        frames['nz'].append(c(-bus.get('accelerations/n-pilot-z-norm')).astype(np.float32) if bus is not None
                            else np.full(n, np.nan, np.float32))
        frames['alive'].append(c(env.alive).copy())
        frames['mpos'].append(c(ms.pos).astype(np.float32))                # north, east, up [m]
        frames['mspd'].append(c(ms.vel.norm(dim=-1)).astype(np.float32))
        frames['mstat'].append(c(ms.status).astype(np.int8))
        frames['seek'].append(c(env.seeker).copy())
        frames['mreason'].append(c(ms.end_reason).astype(np.int8) if hasattr(ms, 'end_reason') else np.zeros(n * M, np.int8))

    orig = env._sim_step

    def sim_step(a):
        orig(a)
        count[0] += 1
        if count[0] % stride == 0:
            capture()
    env._sim_step = sim_step

    capture()                                                               # frame 0 = the start
    dec = {k: [] for k in ('frame', 'action', 'obs', 'node')}
    done = np.zeros(E, bool)
    end_frame = np.zeros(E, np.int64)
    outcome = np.zeros(E, np.int64)
    cause = np.zeros(n, np.int64)
    t0 = time.time()
    for t in range(int(cfg.max_time) + 1):
        if done.all():
            break
        obs = env._obs()
        action = torch.zeros((n, 4), dtype=torch.long, device=dev)
        scripted = env.scripted_action() if any(pl['kind'] in ('bt', 'rule') for pl in pilots.values()) else None
        node = env.bt.node.detach().cpu().numpy().astype(np.int8) if env.bt is not None else np.full(n, -1, np.int8)
        for side, pl in pilots.items():
            rows = pl['rows']
            if pl['kind'] == 'policy':
                with torch.no_grad():
                    a, _, pl['rnn'] = pl['actor'](obs[rows], pl['rnn'], torch.ones((len(rows), 1), device=dev), deterministic=True)
                action[rows] = a.long()
            elif pl['kind'] == 'bt':
                action[rows] = scripted[rows]
            else:                                                           # rule: the parent rule even if a tree is on
                bt, env.bt = env.bt, None
                rule = env.scripted_action()
                env.bt = bt
                action[rows] = rule[rows]
        dec['frame'].append(len(frames['pos']) - 1)
        dec['action'].append(action.cpu().numpy().astype(np.int16))
        dec['obs'].append(obs.detach().cpu().numpy().astype(np.float32))
        dec['node'].append(node)
        env.step(action)
        oc = env.outcome.cpu().numpy()
        ended = (oc != 0) & ~done
        if ended.any():
            end_frame[ended] = len(frames['pos'])                           # frames [0, end) belong to the fight
            outcome[ended] = oc[ended]
            cz = env.cause.cpu().numpy()
            for k in np.nonzero(ended)[0]:
                cause[2 * k:2 * k + 2] = cz[2 * k:2 * k + 2]
        done |= ended
        if t % 30 == 0:
            print(f'  t={t:3d} s  fights over {done.sum()}/{E}  {time.time() - t0:.0f} s', flush=True)
    end_frame[~done] = len(frames['pos'])
    outcome[~done] = 4
    F = {k: np.stack(v) for k, v in frames.items()}
    D = {k: np.stack(v) for k, v in dec.items()}
    print(f'simulated in {time.time() - t0:.0f} s, writing JSON')

    nodes = None
    if env.bt is not None:
        from envs.bvr_bt import NODES
        nodes = list(NODES)
    hdg, clb, spd = list(cfg.heading_offsets_deg), list(cfg.climb_angles_deg), list(cfg.speeds_fps)
    t_thrust = float(ms.p['t_thrust']) if hasattr(ms, 'p') else 8.0
    labels = {'red': short(args.red), 'blue': short(args.blue)}
    summary = []
    for k in range(E):
        L = int(end_frame[k])
        rows = {'red': 2 * k, 'blue': 2 * k + 1}
        fight = dict(meta=dict(red=args.red, blue=args.blue, red_label=labels['red'], blue_label=labels['blue'],
                               config=args.config, overrides=overrides, seed=args.seed, fight=k, hz=hz, frames=L,
                               duration=round((L - 1) / hz, 2), max_time=float(cfg.max_time),
                               outcome=OUTCOME[int(outcome[k])], cause={s: int(cause[rw]) for s, rw in rows.items()},
                               missiles=list(cfg.missiles), radar=bool(getattr(cfg, 'radar', False)),
                               missile_warning=str(getattr(cfg, 'missile_warning', 'always')), t_thrust=t_thrust,
                               heading_offsets_deg=hdg, climb_angles_deg=clb, speeds_fps=spd, bt_nodes=nodes),
                     aircraft={}, missiles=[], decisions=[], events=[])
        # ---- aircraft
        lost_t = {}
        for s, rw in rows.items():
            pos, att = F['pos'][:L, rw], F['att'][:L, rw]
            alive = F['alive'][:L, rw]
            gone = np.nonzero(~alive)[0]
            lost_t[s] = round(gone[0] / hz, 2) if len(gone) else None
            fight['aircraft'][s] = dict(
                label=labels[s], n=r(pos[:, 0], 0), e=r(pos[:, 1], 0), u=r(pos[:, 2], 0),
                roll=r(np.degrees(att[:, 0]), 1), pitch=r(np.degrees(att[:, 1]), 1), yaw=r(np.degrees(att[:, 2]), 1),
                spd=r(F['vt'][:L, rw], 1), aoa=r(np.degrees(F['aoa'][:L, rw]), 1),
                nz=r(np.nan_to_num(F['nz'][:L, rw]), 2), lost_t=lost_t[s],
                lost_cause={0: None, 1: 'shot_down', 2: 'flight_limits'}[int(cause[rw])])
        # ---- missiles
        for s, rw in rows.items():
            other = 'blue' if s == 'red' else 'red'
            for j in range(M):
                sl = rw * M + j
                st = F['mstat'][:L, sl]
                fl = np.nonzero(st == 0)[0]
                if not len(fl):
                    continue
                a0 = int(fl[0])
                after = np.nonzero((st != 0) & (np.arange(L) > a0))[0]
                a1 = int(after[0]) if len(after) else L - 1
                res = {0: 'flying', 1: 'hit', 2: 'miss'}.get(int(st[a1]), 'flying')
                reason = int(F['mreason'][a1, sl])
                seek = F['seek'][a0:a1 + 1, sl].astype(np.int8)
                fight['missiles'].append(dict(
                    side=s, target=other, slot=j, launch_t=round(a0 / hz, 2), end_t=round(a1 / hz, 2), f0=a0,
                    result=res, reason=MISS_REASON.get(reason) if res == 'miss' else None,
                    n=r(F['mpos'][a0:a1 + 1, sl, 0], 0), e=r(F['mpos'][a0:a1 + 1, sl, 1], 0),
                    u=r(F['mpos'][a0:a1 + 1, sl, 2], 0), spd=r(F['mspd'][a0:a1 + 1, sl], 0), seek=seek.tolist()))
        # ---- decisions (every second): what each side chose and what it knew
        for d in range(len(D['frame'])):
            f = int(D['frame'][d])
            if f >= L:
                break
            item = dict(t=round(f / hz, 2))
            for s, rw in rows.items():
                a, o = D['action'][d, rw], D['obs'][d, rw]
                nd = int(D['node'][d, rw])
                item[s] = dict(hdg=hdg[a[0]], climb=clb[a[1]], spd=spd[a[2]], fire=int(a[3]),
                               warned=int(o[21] > 0.5), guiding=int(o[28] > 0.5), lock=int(o[19] > 0.5),
                               locked_by=int(o[20] > 0.5), can_launch=int(o[9] > 0.5),
                               ammo=int(round(o[8] * M)),
                               node=nodes[nd] if (nodes and nd >= 0 and pilots[s]['kind'] == 'bt') else None)
            fight['decisions'].append(item)
        # ---- events
        ev = fight['events']
        P = lambda s, i: np.array([fight['aircraft'][s][c][i] for c in ('n', 'e', 'u')], float)
        for mi, ms_ in enumerate(fight['missiles']):
            s, o = ms_['side'], ms_['target']
            i0 = ms_['f0']
            rng = np.linalg.norm(P(s, i0) - P(o, i0)) / 1000
            k_th = sum(1 for x in fight['missiles'] if x['side'] == s and x['launch_t'] <= ms_['launch_t'])
            ev.append(dict(t=ms_['launch_t'], side=s, kind='launch', missile=mi,
                           text=f"{s.upper()} {k_th}번째 미사일 발사 — 거리 {rng:.1f} km, 고도 {P(s, i0)[2] / FT:,.0f} ft"))
            on = np.nonzero(np.array(ms_['seek']) > 0)[0]
            if len(on):
                i1 = i0 + int(on[0])
                d1 = np.linalg.norm(np.array([ms_['n'][on[0]], ms_['e'][on[0]], ms_['u'][on[0]]]) - P(o, i1)) / 1000
                a1 = np.linalg.norm(P(s, i1) - P(o, i1)) / 1000
                ev.append(dict(t=round(i1 / hz, 2), side=s, kind='seeker', missile=mi,
                               text=f"{s.upper()} 미사일 탐색기 포착 — 미사일→표적 {d1:.1f} km, 발사기→표적 {a1:.1f} km (A-pole)"))
            if ms_['result'] in ('hit', 'miss'):
                i2 = i0 + len(ms_['n']) - 1
                fp = np.linalg.norm(P(s, i2) - P(o, i2)) / 1000
                txt = (f"{s.upper()} 미사일 명중 (F-pole {fp:.1f} km)" if ms_['result'] == 'hit'
                       else f"{s.upper()} 미사일 빗나감 — {ms_['reason']}")
                ev.append(dict(t=ms_['end_t'], side=s, kind=ms_['result'], missile=mi, text=txt))
        for s in rows:
            if lost_t[s] is not None:
                c = fight['aircraft'][s]['lost_cause']
                ev.append(dict(t=lost_t[s], side=s, kind='lost',
                               text=f"{s.upper()} {'격추됨' if c == 'shot_down' else '비행 한계 이탈 (과하중)'}"))
        prev = {'red': 0, 'blue': 0}
        for item in fight['decisions']:
            for s in rows:
                w = item[s]['warned']
                if w and not prev[s]:
                    ev.append(dict(t=item['t'], side=s, kind='warning', text=f"{s.upper()} 미사일 경보 시작"))
                prev[s] = w
        oc = OUTCOME[int(outcome[k])]
        if oc == 'draw':
            spent = all(sum(1 for x in fight['missiles'] if x['side'] == s) >= cfg.missiles[i] for i, s in enumerate(rows))
            end_txt = '무승부 — ' + ('양쪽 미사일 소진' if spent and fight['meta']['duration'] < cfg.max_time - 1 else '시간 초과')
        else:
            end_txt = {'red': 'RED 승리', 'blue': 'BLUE 승리', 'both_lost': '양쪽 모두 격추'}[oc]
        fight['meta']['end_text'] = end_txt
        ev.append(dict(t=fight['meta']['duration'], side=None, kind='end', text='교전 종료: ' + end_txt))
        ev.sort(key=lambda x: x['t'])
        fix_causes(fight, dict(altitude_limit=float(cfg.altitude_limit), accel_g=float(cfg.acceleration_limit) / 32.174))

        fname = f'fight_{k:02d}.json'
        with open(os.path.join(out_dir, fname), 'w') as fh:
            json.dump(fight, fh, ensure_ascii=False, separators=(',', ':'))
        shots = {s: sum(1 for x in fight['missiles'] if x['side'] == s) for s in rows}
        hits = {s: sum(1 for x in fight['missiles'] if x['side'] == s and x['result'] == 'hit') for s in rows}
        rng0 = np.linalg.norm(P('red', 0) - P('blue', 0)) / 1000
        summary.append(dict(file=f'{name}/{fname}', fight=k, outcome=oc, end_text=end_txt,
                            duration=fight['meta']['duration'], start_range_km=round(float(rng0), 1),
                            shots=shots, hits=hits))
        print(f'fight {k:2d}: {end_txt:<18s} {fight["meta"]["duration"]:6.1f} s  start {rng0:4.1f} km  '
              f'shots R{shots["red"]}/B{shots["blue"]}  hits R{hits["red"]}/B{hits["blue"]}')

    run = dict(name=name, red=args.red, blue=args.blue, red_label=labels['red'], blue_label=labels['blue'],
               config=args.config, overrides=overrides, seed=args.seed, hz=hz,
               created=datetime.datetime.now().isoformat(timespec='seconds'), fights=summary)
    with open(os.path.join(out_dir, 'run.json'), 'w') as fh:
        json.dump(run, fh, ensure_ascii=False, indent=1)
    cnt = {}
    for s_ in summary:
        cnt[s_['outcome']] = cnt.get(s_['outcome'], 0) + 1
    print('outcomes:', cnt)
    print(f'saved {out_dir}  ({build_index()} runs in fights/index.json)')


def fix_existing():
    """Re-derive the loss causes in fights already on disk (recordings made before fix_causes existed)."""
    for f in sorted(glob.glob(os.path.join(FIGHTS_DIR, '*', 'fight_*.json'))):
        with open(f) as fh:
            fight = json.load(fh)
        fix_causes(fight)
        with open(f, 'w') as fh:
            json.dump(fight, fh, separators=(',', ':'), ensure_ascii=False)
        print(os.path.relpath(f, FIGHTS_DIR), {s: a['lost_detail'] for s, a in fight['aircraft'].items() if a['lost_t'] is not None})


if __name__ == '__main__':
    if sys.argv[1:] == ['--fix-existing']:
        fix_existing()
        sys.exit(0)
    main()
