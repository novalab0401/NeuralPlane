"""Robustness sweep: fly one trained policy under one perturbation at a time, at increasing strength (no training).

Usage: python robust_sweep.py [policy] [perturbation ...]
  policy: <run>/<episode> as in eval_envelope.py (default final/100)
  perturbation: any of noise obs_delay act_delay cg mass aero (default: all)

Same evaluation as renders/safe_v1/scripts/eval_envelope.py: control_realistic task, seed 42, 1000 envs x 60 s,
deterministic policy, decisions every 0.2 s with the run's command low-pass filter. Each perturbation is applied only
here, at evaluation time:
  noise      Gaussian sensor noise on the states the policy observes; level = multiple of a base accuracy
             (altitude 20 ft, attitude 0.5 deg, airspeed 5 ft/s, alpha/beta 0.5 deg, body rates 0.5 deg/s)
  obs_delay  the policy sees the observation from this many ms ago
  act_delay  the surfaces receive the command from this many ms ago
  cg         center of gravity (fraction of mean chord; nominal 0.30, neutral point 0.35, aft of it = unstable)
  mass       mass and moments of inertia scaled together
  aero       each env's six aerodynamic coefficients (Cx Cy Cz Cl Cm Cn) each scaled by a random 1 +- level
Progress goes to the terminal; results go to ../sweep_<policy>.json/.txt and a plot ../sweep_<policy>.png.
"""
import contextlib
import glob
import io
import json
import os
import sys
import time
import numpy as np
import torch
ROOT = '/home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + '/renders/analysis_report/scripts')
from envs.control_env import ControlEnv
from algorithms.ppo.ppo_actor import PPOActor
from eval_robust import Args

EXP = {'lp': 'safe_ar10_lp', 'final': 'final_lp', 'ar10': 'safe_ar10'}
REPEAT = {'lp': 10, 'final': 10, 'ar10': 10}
LOWPASS = {'lp': 0.3, 'final': 0.3}
N, STEPS, SEED, DEV, DT = int(os.environ.get("SWEEP_N", 1000)), int(os.environ.get("SWEEP_STEPS", 3000)), 42, 'cuda:0', 0.02

# perturbation -> (levels, label, unit); the first level is the nominal model
SWEEP = {
    'noise': ([0, 1, 2, 5, 10], 'sensor noise', 'x base accuracy'),
    'obs_delay': ([0, 20, 60, 100, 200], 'sensor delay', 'ms'),
    'act_delay': ([0, 20, 60, 100, 200], 'command delay', 'ms'),
    'cg': ([0.30, 0.32, 0.34, 0.36, 0.38], 'center of gravity', 'x mean chord'),
    'mass': ([1.0, 0.8, 0.9, 1.1, 1.2], 'mass and inertia', 'x nominal'),
    'aero': ([0, 0.05, 0.1, 0.2, 0.3], 'aero coefficient error', '+- fraction'),
}
# base sensor accuracy per model state (north, east, alt, roll, pitch, yaw, vt, alpha, beta, P, Q, R)
D2R = np.pi / 180
NOISE_STD = torch.tensor([0, 0, 20, .5 * D2R, .5 * D2R, .5 * D2R, 5, .5 * D2R, .5 * D2R, .5 * D2R, .5 * D2R, .5 * D2R])


def say(msg, end='\n'):
    sys.__stderr__.write(msg + end)
    sys.__stderr__.flush()


def run_dir(key):
    hits = sorted(glob.glob(f'{ROOT}/scripts/runs/*_ppo_{EXP[key]}'))
    if not hits:
        sys.exit(f'no run for {key} ({EXP[key]})')
    return hits[-1]


def evaluate(spec, kind=None, level=None, tag=''):
    key, ep = spec.split('/')
    k = REPEAT.get(key, 1)
    lp = LOWPASS.get(key, 1.0)
    with contextlib.redirect_stdout(io.StringIO()):
        env = ControlEnv(num_envs=N, config='control_realistic', model='F16', random_seed=SEED, device=DEV)
    args = Args()
    args.tpdv = dict(dtype=torch.float32, device=torch.device(DEV))
    pol = PPOActor(args, env.observation_space, env.action_space, device=torch.device(DEV))
    pol.load_state_dict(torch.load(f'{run_dir(key)}/episode_{ep}/actor_latest.pt', map_location=DEV))
    pol.eval()

    dyn = env.model.dynamics
    noise_std = torch.zeros(12)
    obs_d = act_d = 0
    if kind == 'noise':
        noise_std = NOISE_STD * level
    elif kind == 'obs_delay':
        obs_d = round(level / 1000 / DT)
    elif kind == 'act_delay':
        act_d = round(level / 1000 / DT)
    elif kind == 'cg':
        dyn.xcg = float(level)
    elif kind == 'mass':
        dyn.mass_scale = float(level)
    elif kind == 'aero' and level > 0:
        g = torch.Generator(device=DEV).manual_seed(SEED)
        dyn.aero_scale = 1 + level * (2 * torch.rand((N, 6), generator=g, device=DEV) - 1)
    noise_std = noise_std.to(DEV)
    noise_gen = torch.Generator(device=DEV).manual_seed(SEED + 1)

    # sensor noise is added inside env.obs(), so it applies exactly where the env computes observations
    if noise_std.any():
        true_obs = env.obs

        def noisy_obs():
            m = env.model
            s_true = m.s
            m.s = s_true + torch.randn(s_true.shape, generator=noise_gen, device=DEV) * noise_std
            o = true_obs()
            m.s = s_true
            return o
        env.obs = noisy_obs

    with contextlib.redirect_stdout(io.StringIO()):
        obs = env.reset()
    obs_hist = [obs.clone() for _ in range(obs_d + 1)]
    act_hist = None
    rnn = torch.zeros((N, 1, 128), device=DEV)
    masks = torch.ones((N, 1), device=DEV)
    ok = fail = 0
    t_success = []
    e_start = torch.zeros(N, device=DEV)
    e_min = torch.zeros(N, device=DEV)
    e_drop = []
    acc = dict(steps=0, aoa25=0, nz_out=0, beta_sq=0.0)
    alpha_max, nz_max, nz_min = -1e9, -1e9, 1e9
    since = torch.zeros(N, dtype=torch.long, device=DEV)
    a = None
    new_ep = torch.ones(N, dtype=torch.bool, device=DEV)
    t0 = time.time()
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        for t in range(STEPS):
            seen = obs_hist[0]
            a_new, _, rnn_new = pol(seen, rnn, masks, deterministic=True)
            decide = (since % k == 0)
            if lp < 1.0:
                a_new = a_new.clamp(-1, 1)
                if a is not None:
                    filt = a_new.clone()
                    filt[:, 1:4] = a[:, 1:4] + lp * (a_new[:, 1:4] - a[:, 1:4])
                    a_new = torch.where(new_ep[:, None], a_new, filt)
                new_ep_now = new_ep.clone()
                new_ep = new_ep & ~decide
            else:
                new_ep_now = new_ep.clone()
                new_ep = new_ep & ~decide
            a = a_new if a is None else torch.where(decide[:, None], a_new, a)
            rnn = torch.where(decide[:, None, None], rnn_new, rnn)
            since += 1
            # command delay: a new episode starts with its whole command history equal to its first command
            if act_hist is None:
                act_hist = [a.clone() for _ in range(act_d + 1)]
            else:
                act_hist.append(a.clone())
                act_hist.pop(0)
                for h in act_hist:
                    h[new_ep_now] = a[new_ep_now]
            obs, r, done, bad, _, _ = env.step(act_hist[0])
            done, bad = done.view(-1).bool(), bad.view(-1).bool()
            m = env.model
            fresh = env.step_count <= 1
            # sensor delay: a new episode starts with its whole observation history equal to its first observation
            obs_hist.append(obs.clone())
            obs_hist.pop(0)
            if fresh.any():
                for h in obs_hist:
                    h[fresh] = obs[fresh]
            alpha = torch.rad2deg(m.get_AOA()); beta = torch.rad2deg(m.get_AOS()); _, _, nz = m.get_accels()
            _, _, alt = m.get_position(); vt = m.get_vt()
            eh = alt + vt ** 2 / (2 * 32.174)
            e_start = torch.where(fresh, eh, e_start)
            e_min = torch.where(fresh, eh, torch.minimum(e_min, eh))
            valid = ~fresh
            acc['steps'] += int(valid.sum())
            acc['aoa25'] += int((valid & (alpha > 25)).sum())
            acc['nz_out'] += int((valid & ((nz > 9) | (nz < -3))).sum())
            acc['beta_sq'] += float((beta[valid] ** 2).sum())
            if valid.any():
                alpha_max = max(alpha_max, float(alpha[valid].max()))
                nz_max = max(nz_max, float(nz[valid].max())); nz_min = min(nz_min, float(nz[valid].min()))
            fin = done | bad
            rnn[fin] = 0
            since[fin] = 0
            new_ep |= fin
            if fin.any():
                ok += int(done.sum()); fail += int(bad.sum())
                t_success += (env.step_count[done].float() * DT).tolist()
                e_drop += (e_start[fin] - e_min[fin]).tolist()
            if (t + 1) % 150 == 0:
                n_ep = ok + fail
                rate = f'{ok / n_ep * 100:5.1f}%' if n_ep else '  -  '
                bar = '#' * ((t + 1) * 30 // STEPS)
                say(f'\r  {tag:<34} [{bar:<30}] {(t + 1) * DT:4.0f}/{STEPS * DT:.0f} s  '
                    f'episodes {n_ep:5d}  success {rate}  ({time.time() - t0:.0f}s)', end='')
    s = acc['steps']
    say('')
    return dict(episodes=ok + fail, success=ok / max(ok + fail, 1),
                t_success=float(np.mean(t_success)) if t_success else float('nan'),
                aoa25=acc['aoa25'] / s, alpha_max=alpha_max, nz_out=acc['nz_out'] / s, nz_max=nz_max, nz_min=nz_min,
                beta_rms=(acc['beta_sq'] / s) ** 0.5, e_drop=float(np.mean(e_drop)) if e_drop else float('nan'))


def line(level, unit, r):
    return (f'{level:>6} {unit:<16} success {r["success"] * 100:5.1f}%  time {r["t_success"]:4.1f} s  '
            f'AoA>25 {r["aoa25"] * 100:4.1f}% (max {r["alpha_max"]:5.1f})  Nz {r["nz_min"]:5.1f}~{r["nz_max"]:4.1f}  '
            f'beta RMS {r["beta_rms"]:4.2f}  energy lost {r["e_drop"]:5.0f} ft  ({r["episodes"]} episodes)')


def plot(results, spec, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    kinds = [k for k in SWEEP if k in results]
    rows = [('success', 'success (%)', 100), ('t_success', 'time to success (s)', 1), ('aoa25', 'time AoA > 25 deg (%)', 100)]
    fig, axes = plt.subplots(len(rows), len(kinds), figsize=(3.2 * len(kinds), 2.6 * len(rows)), squeeze=False)
    for j, kind in enumerate(kinds):
        levels, label, unit = SWEEP[kind]
        pts = sorted((float(l), results[kind][str(l)]) for l in levels if str(l) in results[kind])
        x = [p[0] for p in pts]
        for i, (key, ylabel, mul) in enumerate(rows):
            ax = axes[i][j]
            ax.plot(x, [p[1][key] * mul for p in pts], color='#2a6fdb', lw=2, marker='o', ms=6)
            ax.axvline(SWEEP[kind][0][0], color='#999999', lw=1, ls=':')
            ax.grid(color='#e5e5e5', lw=0.8)
            ax.spines[['top', 'right']].set_visible(False)
            if key == 'success':
                ax.set_ylim(0, 102)
                ax.set_title(label, fontsize=11)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == len(rows) - 1:
                ax.set_xlabel(unit)
    fig.suptitle(f'Robustness of {spec} (dotted line = nominal model)', fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    argv = sys.argv[1:]
    spec = argv[0] if argv and '/' in argv[0] else 'final/100'
    kinds = [a for a in argv if a in SWEEP] or list(SWEEP)
    name = spec.replace('/', '_')
    jpath = f'{OUT}/sweep_{name}.json'
    results = json.load(open(jpath)) if os.path.exists(jpath) else {}
    total = sum(len(SWEEP[k][0]) for k in kinds)
    say(f'Robustness sweep of {spec}: {len(kinds)} perturbations, about {total} runs of ~1 min (nominal shared)')
    nominal = None
    t_all = time.time()
    for kind in kinds:
        levels, label, unit = SWEEP[kind]
        say(f'\n=== {label} ({unit}) ===')
        results.setdefault(kind, {})
        for i, level in enumerate(levels):
            if i == 0 and nominal is not None:
                r = nominal   # the first level of every perturbation is the unperturbed model
            else:
                r = evaluate(spec, kind, level, tag=f'{label} = {level}')
                if i == 0:
                    nominal = r
            results[kind][str(level)] = r
            say('  ' + line(level, unit, r))
            json.dump(results, open(jpath, 'w'), indent=1)
    with open(f'{OUT}/sweep_{name}.txt', 'w') as f:
        for kind in results:
            levels, label, unit = SWEEP[kind]
            f.write(f'=== {label} ({unit}) ===\n')
            for level in sorted(results[kind], key=float):
                f.write(line(level, unit, results[kind][level]) + '\n')
            f.write('\n')
    plot(results, spec, f'{OUT}/sweep_{name}.png')
    say(f'\nDone in {(time.time() - t_all) / 60:.0f} min. Results: renders/robustness/sweep_{name}.txt, plot: sweep_{name}.png')


if __name__ == '__main__':
    main()
