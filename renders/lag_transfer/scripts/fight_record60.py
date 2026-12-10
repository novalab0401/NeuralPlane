"""
Record BVR fights at every simulation step (1/60 s on lag_f16 / JSBSim) for the 3D video (fight_video3d.py).

The env records only every 0.2 s; to show attitude jitter, this wraps env._sim_step (the env code is not changed)
and keeps, after every step, for every aircraft and missile:
    s      (12)  north, east [ft], altitude [ft], phi, theta, psi, vt [ft/s], alpha, beta, p, q, r [rad, rad/s]
    u      (5)   thrust [lbf], elevator, aileron, rudder [deg] (JSBSim surface positions), leading-edge flap [deg]
    cmd    (4)   what the flight controller sent: throttle, elevator, aileron, rudder (normalised -1..1)
    nz           load factor [g] (JSBSim n-pilot-z, sign flipped: +1 in level flight); nan if the model has none
    alive, missile pos/vel [m, north-east-up], status, time since launch
Fights are numbered as in compare_fights.py (same --fights and --seed give the same starts).

usage:
    python fight_record60.py bvr_dodge_robust bvr_dodge_robust/19 [--fights 40] [--seed 3] [--sim lag_f16|jsbsim]
output: renders/lag_transfer/video3d/rec60_<config>_<pilot>_<sim>_seed<seed>_n<fights>.npz (never overwritten)
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from envs.bvr_env import BVREnv  # noqa: E402
from compare_fights import make_pilot  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(HERE), 'video3d')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('config')
    p.add_argument('pilot')
    p.add_argument('--fights', type=int, default=40)
    p.add_argument('--seed', type=int, default=3)
    p.add_argument('--sim', default='lag_f16', help='lag_f16 (NeuralPlane GPU port) or jsbsim (LAG)')
    p.add_argument('--device', default='cpu')
    args = p.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    tag = f"{args.config}_{args.pilot.replace('/', '-')}_{args.sim}_seed{args.seed}_n{args.fights}"
    out = os.path.join(OUT_DIR, f'rec60_{tag}.npz')
    if os.path.exists(out):
        print('already recorded:', out)
        return

    o = dict(aircraft_model=args.sim, controller='fcs')
    if '/' not in args.pilot:
        o['opponent'] = 'self'
    env = BVREnv(num_envs=args.fights, config=args.config, random_seed=args.seed, device=args.device, overrides=o)
    env.reset()
    pilot = make_pilot(args.pilot, env, args.seed)
    E, M, n = args.fights, env.M, env.n
    m, ms = env.model, env.missiles
    bus = getattr(getattr(m, 'sim', None), 'bus', None)

    buf = {k: [] for k in ('s', 'u', 'cmd', 'nz', 'alive', 'mpos', 'mvel', 'mstat', 'mt', 'act')}
    orig = env._sim_step

    def sim_step(a):
        orig(a)
        buf['s'].append(m.s.detach().double().cpu().numpy().astype(np.float64))
        buf['u'].append(m.u.detach().float().cpu().numpy())
        buf['cmd'].append(a.detach().float().cpu().numpy())
        if bus is not None:
            buf['nz'].append((-bus.get('accelerations/n-pilot-z-norm')).detach().float().cpu().numpy())
        elif hasattr(m, 'fdm'):                         # LAG / JSBSim: one FGFDMExec per aircraft
            buf['nz'].append(np.array([-m.fdm[i]['accelerations/n-pilot-z-norm'] for i in range(n)], np.float32))
        else:
            buf['nz'].append(np.full(n, np.nan, np.float32))
        buf['alive'].append(env.alive.detach().cpu().numpy().copy())
        buf['mpos'].append(ms.pos.detach().float().cpu().numpy())
        buf['mvel'].append(ms.vel.detach().float().cpu().numpy())
        buf['mstat'].append(ms.status.detach().cpu().numpy().astype(np.int8))
        buf['mt'].append(ms.t.detach().float().cpu().numpy())
        buf['act'].append(env.action.detach().cpu().numpy().astype(np.int16)[:, :3] if getattr(env, 'action', None) is not None
                          else np.zeros((n, 3), np.int16))
    env._sim_step = sim_step

    done = np.zeros(E, bool)
    end_step = np.full(E, -1, np.int64)
    outcome = np.zeros(E, np.int64)
    cause = np.zeros(n, np.int64)
    t0 = time.time()
    for t in range(int(env.config.max_time) + 1):
        if done.all():
            break
        obs = env._obs()[env.learner].cpu()
        env.step(pilot(obs, t).to(env.device))
        oc = env.outcome.cpu().numpy()
        ended = (oc != 0) & ~done
        if ended.any():
            # the fight ended inside this decision; everything recorded up to now belongs to it (restart comes after)
            end_step[ended] = len(buf['s'])
            outcome[ended] = oc[ended]
            c = env.cause.cpu().numpy()
            for k in np.nonzero(ended)[0]:
                cause[2 * k:2 * k + 2] = c[2 * k:2 * k + 2]
        done |= ended
        if t % 20 == 0:
            print(f'  decision {t:3d}  steps {len(buf["s"])}  fights over {done.sum()}/{E}  {time.time() - t0:.0f} s', flush=True)
    end_step[~done] = len(buf['s'])

    arr = {k: np.stack(v) for k, v in buf.items()}
    np.savez_compressed(out, **arr, end_step=end_step, outcome=outcome, cause=cause, dt=env.dt, M=M,
                        missiles=np.array(env.config.missiles), learner=env.learner.cpu().numpy(),
                        heading_offsets_deg=np.array(env.config.heading_offsets_deg),
                        climb_angles_deg=np.array(env.config.climb_angles_deg),
                        speeds_fps=np.array(env.config.speeds_fps),
                        t_thrust=float(ms.p['t_thrust']) if hasattr(ms, 'p') else 8.0,
                        info=np.array(f'{args.config} pilot={args.pilot} sim={args.sim} seed={args.seed} fights={E}'))
    print('saved', out, f'({time.time() - t0:.0f} s)')
    for k in range(E):
        st = arr['mstat'][end_step[k] - 1, (2 * k) * M:(2 * k + 2) * M]
        print(f'fight {k:2d}: outcome {outcome[k]:+d}  end {end_step[k] * env.dt:6.1f} s  missile status {st.tolist()}  '
              f'cause red {cause[2 * k]} blue {cause[2 * k + 1]}')


if __name__ == '__main__':
    main()
