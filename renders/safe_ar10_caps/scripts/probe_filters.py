"""Quick probe, no training: fly the trained safe_ar10 policy with its surface commands passed through a filter,
to see how much each structural smoothing method can cut surface movement (the policy has not adapted to the
filter, so success here is a pessimistic bound).

Filters act once per 0.2 s decision on the elevator/aileron/rudder commands (throttle untouched):
  none       : as trained
  step<k>    : command may change by at most k (in [-1, 1] units) per decision
  lowpass<a> : command = previous + a * (policy command - previous)
"""
import contextlib, io, sys
import torch
sys.argv, ARGV = ['x'], sys.argv
with contextlib.redirect_stdout(io.StringIO()):
    sys.path.insert(0, '/home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane/renders/safe_v1/scripts')
    import eval_envelope as ee
from envs.control_env import ControlEnv
from algorithms.ppo.ppo_actor import PPOActor

N, STEPS, DEV, K = 1000, 3000, 'cuda:0', 10


def run(filt):
    env = ControlEnv(num_envs=N, config='control_realistic', model='F16', random_seed=ee.SEED, device=DEV)
    args = ee.Args(); args.tpdv = dict(dtype=torch.float32, device=torch.device(DEV))
    pol = PPOActor(args, env.observation_space, env.action_space, device=torch.device(DEV))
    pol.load_state_dict(torch.load(f'{ee.run_dir("ar10")}/episode_49/actor_latest.pt', map_location=DEV)); pol.eval()
    m = env.model; max_step = m.u_rate[1:4] * m.dt
    obs = env.reset(); rnn = torch.zeros((N, 1, 128), device=DEV); masks = torch.ones((N, 1), device=DEV)
    since = torch.zeros(N, dtype=torch.long, device=DEV); a = None; new_ep = torch.ones(N, dtype=torch.bool, device=DEV)
    ok = fail = 0; tsucc = []; du2 = torch.zeros(3, device=DEV); rev = torch.zeros(3, device=DEV); n = 0
    aoa = 0; prev_d = None
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        for t in range(STEPS):
            a_pol, _, rnn_new = pol(obs, rnn, masks, deterministic=True)
            a_pol = a_pol.clamp(-1, 1)
            decide = since % K == 0
            if a is None:
                a = a_pol.clone()
            cand = a_pol.clone()
            if filt != 'none':
                prev = a[:, 1:4]
                if filt.startswith('step'):
                    k = float(filt[4:]); cand[:, 1:4] = prev + (a_pol[:, 1:4] - prev).clamp(-k, k)
                else:
                    al = float(filt[7:]); cand[:, 1:4] = prev + al * (a_pol[:, 1:4] - prev)
                cand = torch.where(new_ep[:, None], a_pol, cand)   # a new episode starts from the policy's command
            a = torch.where(decide[:, None], cand, a)
            rnn = torch.where(decide[:, None, None], rnn_new, rnn); since += 1
            new_ep = new_ep & ~decide
            fresh = env.step_count <= 1
            obs, r, done, bad, _, _ = env.step(a)
            v = ~fresh
            d = m.u[:, 1:4] - m.recent_u[:, 1:4]
            du2 += (((d / max_step) ** 2) * v[:, None]).sum(0); n += int(v.sum())
            if prev_d is not None:
                rev += ((torch.sign(d) * torch.sign(prev_d) < 0) & (d.abs() > .05) & (prev_d.abs() > .05) & v[:, None]).sum(0)
            prev_d = torch.where(v[:, None], d, torch.zeros_like(d))
            aoa += int((v & (torch.rad2deg(m.get_AOA()) > 25)).sum())
            done, bad = done.view(-1).bool(), bad.view(-1).bool(); fin = done | bad
            ok += int(done.sum()); fail += int(bad.sum()); tsucc += (env.step_count[done].float() * 0.02).tolist()
            rnn[fin] = 0; since[fin] = 0; new_ep |= fin
    return dict(success=ok / max(ok + fail, 1), t=sum(tsucc) / max(len(tsucc), 1), du2=(du2 / n).tolist(),
                rev=(rev / (n * 0.02)).tolist(), aoa=aoa / n)


print(f'{"filter":12s} {"success":>8s} {"time":>6s}   (du/du_max)^2 el/ail/rud   reversals/s el/ail/rud   AoA>25')
for f in ARGV[1:] or ['none', 'step0.5', 'step0.25', 'step0.1', 'lowpass0.5', 'lowpass0.3']:
    r = run(f)
    print(f'{f:12s} {r["success"]:8.1%} {r["t"]:5.1f}s   ' + '/'.join(f'{x:.2f}' for x in r['du2'])
          + '         ' + '/'.join(f'{x:.1f}' for x in r['rev']) + f'          {r["aoa"]:.1%}')
