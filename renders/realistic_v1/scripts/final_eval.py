"""Evaluate checkpoints of the realistic run on control_realistic (GPU, deterministic).

Per episode: success, failure reason (classified from the state at termination), target pitch bin, duration.
Smoothness: mean |d elevator| per step (deg) and elevator direction reversals per second.
"""
import contextlib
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

RUNS = {'v1': ROOT + '/scripts/runs/2026-11-13_14-56-13_Control_control_realistic_F16_ppo_realistic_v1',
        'cont': ROOT + '/scripts/runs/2026-11-13_19-50-43_Control_control_realistic_F16_ppo_realistic_v1_cont'}
CKPTS = sys.argv[1:] or ['v1/30', 'v1/40', 'v1/49']  # <run>/<episode>, e.g. cont/49
N, STEPS, SEED, DEV, DT = 1000, 3000, 42, 'cuda:0', 0.02
BINS = [(-60, -30), (-30, -10), (-10, 10), (10, 30), (30, 60)]


def evaluate(it):
    env = ControlEnv(num_envs=N, config='control_realistic', model='F16', random_seed=SEED, device=DEV)
    args = Args()
    args.tpdv = dict(dtype=torch.float32, device=torch.device(DEV))
    pol = PPOActor(args, env.observation_space, env.action_space, device=torch.device(DEV))
    pol.load_state_dict(torch.load(f'{RUNS[it.split("/")[0]]}/episode_{it.split("/")[1]}/actor_latest.pt', map_location=DEV))
    pol.eval()
    cfg = env.config
    obs = env.reset()
    rnn = torch.zeros((N, 1, 128), device=DEV)
    masks = torch.ones((N, 1), device=DEV)
    eps = []  # (success, reason, target_pitch_deg, duration_s)
    prev_el = prev_d = None
    abs_d, reversals, counted = 0.0, 0, 0
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        for t in range(STEPS):
            a, _, rnn = pol(obs, rnn, masks, deterministic=True)
            obs, r, done, bad, _, _ = env.step(a)
            el = env.model.u[:, 1].clone()
            fresh = env.step_count <= 1
            if prev_el is not None:
                d = el - prev_el
                valid = ~fresh
                abs_d += float(d[valid].abs().sum()); counted += int(valid.sum())
                if prev_d is not None:
                    rev = (torch.sign(d) * torch.sign(prev_d) < 0) & (d.abs() > 0.05) & (prev_d.abs() > 0.05) & valid
                    reversals += int(rev.sum())
                prev_d = torch.where(valid, d, torch.zeros_like(d))
            prev_el = el
            fin = (done | bad).bool().view(-1)
            rnn[fin] = 0
            if fin.any():
                _, _, alt = env.model.get_position()
                mach = env.model.get_vt() * 0.3048 / 340
                tp = torch.rad2deg(env.task.target_pitch)
                sc = env.step_count.view(-1)
                for i in torch.nonzero(fin).view(-1).tolist():
                    if bool(done.view(-1)[i]):
                        reason = 'success'
                    elif alt[i] < cfg.altitude_limit:
                        reason = 'low altitude'
                    elif mach[i] > cfg.max_velocity:
                        reason = 'too fast'
                    elif mach[i] < cfg.min_velocity:
                        reason = 'too slow'
                    elif sc[i] >= 2500:
                        reason = 'timeout (50 s)'
                    else:
                        reason = 'extreme state'
                    eps.append((reason == 'success', reason, float(tp[i]), float(sc[i]) * DT))
    return eps, abs_d / counted, reversals / (counted * DT)


for it in CKPTS:
    s = time.time()
    eps, mean_d, rev_rate = evaluate(it)
    ok = np.array([e[0] for e in eps]); tp = np.array([e[2] for e in eps]); dur = np.array([e[3] for e in eps])
    reasons = {}
    for e in eps:
        reasons[e[1]] = reasons.get(e[1], 0) + 1
    print(f'\n=== {it}  {len(eps)} episodes, {time.time() - s:.0f}s ===')
    print(f'success {ok.mean() * 100:.1f}%   mean time to success {dur[ok].mean():.1f} s')
    print('outcomes: ' + ', '.join(f'{k} {v / len(eps) * 100:.1f}%' for k, v in sorted(reasons.items(), key=lambda x: -x[1])))
    for lo, hi in BINS:
        m = (tp >= lo) & (tp < hi)
        print(f'  target pitch {lo:+3d}~{hi:+3d} deg: success {ok[m].mean() * 100:5.1f}%  (n={m.sum()})')
    print(f'elevator: mean |change| {mean_d:.3f} deg/step, direction reversals {rev_rate:.2f} /s')
