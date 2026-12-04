"""Why do the surfaces still move at full rate? Command shape and chatter vs tracking error.

Usage: python chatter_cause.py scratch/49 ar10/49
Same eval setup as renders/safe_v1/scripts/eval_envelope.py (control_realistic task, seed 42, deterministic).
"""
import contextlib, io, sys
import torch
sys.path.insert(0, '/home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane/renders/safe_v1/scripts')
import eval_envelope as ee   # noqa: E402  (reuses its run lookup, Args and constants; its __main__ loop does not run on import)
from envs.control_env import ControlEnv
from algorithms.ppo.ppo_actor import PPOActor
from utils_wrap import wrap_err

N, STEPS, DEV = 1000, 1500, 'cuda:0'
SURF = ('elevator', 'aileron', 'rudder')
BINS = [(0, 5), (5, 15), (15, 45), (45, 1e9)]   # combined tracking error, deg-equivalent


def run(spec):
    key, ep = spec.split('/')
    k = ee.REPEAT.get(key, 1)
    env = ControlEnv(num_envs=N, config='control_realistic', model='F16', random_seed=ee.SEED, device=DEV)
    args = ee.Args(); args.tpdv = dict(dtype=torch.float32, device=torch.device(DEV))
    pol = PPOActor(args, env.observation_space, env.action_space, device=torch.device(DEV))
    pol.load_state_dict(torch.load(f'{ee.run_dir(key)}/episode_{ep}/actor_latest.pt', map_location=DEV)); pol.eval()
    m = env.model
    max_step = m.u_rate[1:4] * m.dt
    obs = env.reset(); rnn = torch.zeros((N, 1, 128), device=DEV); masks = torch.ones((N, 1), device=DEV)
    since = torch.zeros(N, dtype=torch.long, device=DEV); a = None
    sat = torch.zeros(3, device=DEV); gap = torch.zeros(3, device=DEV); ndec = 0
    full = torch.zeros(3, device=DEV); nstep = 0
    bin_du = torch.zeros(len(BINS), device=DEV); bin_n = torch.zeros(len(BINS), device=DEV)
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        for t in range(STEPS):
            a_new, _, rnn_new = pol(obs, rnn, masks, deterministic=True)
            decide = since % k == 0
            a = a_new if a is None else torch.where(decide[:, None], a_new, a)
            rnn = torch.where(decide[:, None, None], rnn_new, rnn); since += 1
            fresh = env.step_count <= 1
            # command shape at decision time: how close to the end stops, how far from where the surface is now
            cmd = m.u_min[1:4] + (a[:, 1:4].clamp(-1, 1) + 1) / 2 * (m.u_max[1:4] - m.u_min[1:4])
            d = decide & ~fresh
            sat += ((a[:, 1:4].abs() > 0.9) & d[:, None]).sum(0)
            gap += (((cmd - m.u[:, 1:4]).abs() / max_step).clamp(max=50) * d[:, None]).sum(0); ndec += int(d.sum())
            # tracking error before the step (deg-equivalent): pitch, heading in deg, speed 20 ft/s ~ 5 deg
            roll, pitch, heading = m.get_posture(); vt = m.get_vt()
            err = torch.sqrt(torch.rad2deg(wrap_err(pitch - env.task.target_pitch)) ** 2
                             + torch.rad2deg(wrap_err(heading - env.task.target_heading)) ** 2
                             + ((vt - env.task.target_vt) / 4) ** 2)
            obs, r, done, bad, _, _ = env.step(a)
            v = ~fresh
            du2 = (((m.u[:, 1:4] - m.recent_u[:, 1:4]) / max_step) ** 2)
            full += ((du2 > 0.9) & v[:, None]).sum(0); nstep += int(v.sum())
            tot = du2.sum(1)
            for i, (lo, hi) in enumerate(BINS):
                sel = v & (err >= lo) & (err < hi)
                bin_du[i] += tot[sel].sum(); bin_n[i] += sel.sum()
            fin = done.view(-1).bool() | bad.view(-1).bool()
            rnn[fin] = 0; since[fin] = 0
    print(f'\n=== {spec} (decides every {k * 0.02:.2f} s) ===')
    print('commands near an end stop (|a|>0.9):  ' + ', '.join(f'{n} {v:.0%}' for n, v in zip(SURF, (sat / ndec).tolist())))
    print('command distance from current position, in one-step max moves:  ' + ', '.join(f'{n} {v:.1f}' for n, v in zip(SURF, (gap / ndec).tolist())))
    print('time a surface moves at >95% of its max rate:  ' + ', '.join(f'{n} {v:.0%}' for n, v in zip(SURF, (full / nstep).tolist())))
    print('sum of (du/du_max)^2 by tracking error:')
    for (lo, hi), s, n in zip(BINS, bin_du.tolist(), bin_n.tolist()):
        print(f'   error {lo:>3}-{hi if hi < 1e8 else "inf":>3} deg: {s / max(n, 1):.2f}  ({n / nstep:.0%} of time)')


for spec in sys.argv[1:]:
    run(spec)
