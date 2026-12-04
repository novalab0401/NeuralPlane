"""Before/after evaluation for the envelope-reward experiment (GPU, deterministic, same task and seed for every policy).

Usage: python eval_envelope.py cont/49 safe/49
  <run>/<episode>; runs are found by experiment name under scripts/runs (cont = realistic_v1_cont, safe = safe_v1).
Every policy flies the control_realistic task (same targets and terminations as control_realistic_safe;
only the reward differs), so the numbers are directly comparable.
"""
import contextlib
import glob
import io
import sys
import time
import numpy as np
import torch
ROOT = '/home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane'
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + '/renders/analysis_report/scripts')
from envs.control_env import ControlEnv
from algorithms.ppo.ppo_actor import PPOActor
from eval_robust import Args

EXP = {'v1': 'realistic_v1', 'cont': 'realistic_v1_cont', 'safe': 'safe_v1', 'safe2': 'safe_v2',
       'scratch': 'safe_scratch', 'ar10': 'safe_ar10', 'caps': 'safe_ar10_caps', 'lp': 'safe_ar10_lp', 'final': 'final_lp'}
# simulation steps each decision is held for (the run's action_repeat); others decide every step
REPEAT = {'ar10': 10, 'caps': 10, 'lp': 10, 'final': 10}
# command low-pass filter that is part of the run's env (command_lowpass), applied per decision as in
# env_base._repeat_step: surface command = previous + alpha * (policy command - previous)
LOWPASS = {'lp': 0.3, 'final': 0.3}
N, STEPS, SEED, DEV, DT = 1000, 3000, 42, 'cuda:0', 0.02
SURF = ('elevator', 'aileron', 'rudder')


def run_dir(key):
    hits = sorted(glob.glob(f'{ROOT}/scripts/runs/*_ppo_{EXP[key]}'))
    if not hits:
        sys.exit(f'no run for {key} ({EXP[key]})')
    return hits[-1]


def evaluate(spec):
    key, ep = spec.split('/')
    k = REPEAT.get(key, 1)
    lp = LOWPASS.get(key, 1.0)
    env = ControlEnv(num_envs=N, config='control_realistic', model='F16', random_seed=SEED, device=DEV)
    args = Args()
    args.tpdv = dict(dtype=torch.float32, device=torch.device(DEV))
    pol = PPOActor(args, env.observation_space, env.action_space, device=torch.device(DEV))
    pol.load_state_dict(torch.load(f'{run_dir(key)}/episode_{ep}/actor_latest.pt', map_location=DEV))
    pol.eval()
    rate = env.model.u_rate[1:4] * env.model.dt
    obs = env.reset()
    rnn = torch.zeros((N, 1, 128), device=DEV)
    masks = torch.ones((N, 1), device=DEV)
    ok = fail = 0
    t_success = []
    e_start = torch.zeros(N, device=DEV)
    e_min = torch.zeros(N, device=DEV)
    e_drop = []
    acc = dict(steps=0, aoa25=0, nz_out=0, beta5=0, beta_sq=0.0)
    alpha_max, nz_max, nz_min = -1e9, -1e9, 1e9
    du_sq = torch.zeros(3, device=DEV)
    rev = torch.zeros(3, device=DEV)
    prev_u = prev_d = None
    since = torch.zeros(N, dtype=torch.long, device=DEV)   # sim steps since this env's last decision
    a = None
    new_ep = torch.ones(N, dtype=torch.bool, device=DEV)   # for the low-pass filter: first decision of an episode
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        for t in range(STEPS):
            # with action repeat, each env decides on its own clock (every k sim steps, and right after a reset),
            # as in env_base._repeat_step; metrics below are still taken every 0.02 s sim step
            a_new, _, rnn_new = pol(obs, rnn, masks, deterministic=True)
            decide = (since % k == 0)
            if lp < 1.0:
                a_new = a_new.clamp(-1, 1)
                if a is not None:
                    filt = a_new.clone()
                    filt[:, 1:4] = a[:, 1:4] + lp * (a_new[:, 1:4] - a[:, 1:4])
                    a_new = torch.where(new_ep[:, None], a_new, filt)
                new_ep = new_ep & ~decide
            a = a_new if a is None else torch.where(decide[:, None], a_new, a)
            rnn = torch.where(decide[:, None, None], rnn_new, rnn)
            since += 1
            obs, r, done, bad, _, _ = env.step(a)
            done, bad = done.view(-1).bool(), bad.view(-1).bool()
            m = env.model
            alpha = torch.rad2deg(m.get_AOA()); beta = torch.rad2deg(m.get_AOS()); _, _, nz = m.get_accels()
            _, _, alt = m.get_position(); vt = m.get_vt()
            eh = alt + vt ** 2 / (2 * 32.174)
            fresh = env.step_count <= 1
            e_start = torch.where(fresh, eh, e_start)
            e_min = torch.where(fresh, eh, torch.minimum(e_min, eh))
            valid = ~fresh
            acc['steps'] += int(valid.sum())
            acc['aoa25'] += int((valid & (alpha > 25)).sum())
            acc['nz_out'] += int((valid & ((nz > 9) | (nz < -3))).sum())
            acc['beta5'] += int((valid & (beta.abs() > 5)).sum())
            acc['beta_sq'] += float((beta[valid] ** 2).sum())
            if valid.any():
                alpha_max = max(alpha_max, float(alpha[valid].max()))
                nz_max = max(nz_max, float(nz[valid].max())); nz_min = min(nz_min, float(nz[valid].min()))
            u = m.u[:, 1:4].clone()
            if prev_u is not None:
                d = u - prev_u
                du_sq += ((d / rate) ** 2 * valid[:, None]).sum(0)
                if prev_d is not None:
                    rv = (torch.sign(d) * torch.sign(prev_d) < 0) & (d.abs() > 0.05) & (prev_d.abs() > 0.05) & valid[:, None]
                    rev += rv.sum(0)
                prev_d = torch.where(valid[:, None], d, torch.zeros_like(d))
            prev_u = u
            fin = done | bad
            rnn[fin] = 0
            since[fin] = 0
            new_ep |= fin
            if fin.any():
                ok += int(done.sum()); fail += int(bad.sum())
                t_success += (env.step_count[done].float() * DT).tolist()
                e_drop += (e_start[fin] - e_min[fin]).tolist()
    s = acc['steps']
    return dict(episodes=ok + fail, success=ok / (ok + fail), t_success=np.mean(t_success),
                aoa25=acc['aoa25'] / s, alpha_max=alpha_max, nz_out=acc['nz_out'] / s, nz_max=nz_max, nz_min=nz_min,
                beta_rms=(acc['beta_sq'] / s) ** 0.5, beta5=acc['beta5'] / s,
                du_sq=(du_sq / s).tolist(), rev=(rev / (s * DT)).tolist(), e_drop=np.mean(e_drop))


for spec in sys.argv[1:] or ['cont/49']:
    t0 = time.time()
    r = evaluate(spec)
    print(f'\n=== {spec}  ({r["episodes"]} episodes, {time.time() - t0:.0f}s) ===')
    print(f'success {r["success"] * 100:.1f}%   mean time to success {r["t_success"]:.1f} s')
    print(f'AoA > 25 deg: {r["aoa25"] * 100:.1f}% of time, max {r["alpha_max"]:.1f} deg')
    print(f'Nz outside +9/-3 g: {r["nz_out"] * 100:.2f}% of time, range {r["nz_min"]:.1f} ~ {r["nz_max"]:.1f} g')
    print(f'sideslip: RMS {r["beta_rms"]:.2f} deg, |beta| > 5 deg {r["beta5"] * 100:.1f}% of time')
    print('surface movement (du/du_max)^2: ' + ', '.join(f'{n} {v:.2f}' for n, v in zip(SURF, r['du_sq'])))
    print('direction reversals per second: ' + ', '.join(f'{n} {v:.1f}' for n, v in zip(SURF, r['rev'])))
    print(f'energy height lost per episode (start - lowest): {r["e_drop"]:.0f} ft')
