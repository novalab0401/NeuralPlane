"""
How often does a trained BVR policy's choice hinge on a tiny difference?

Flies the policy (deterministic) through N fights of a config on the GPU port. At every decision of a learner still
flying, the clean observation's choice is compared with the choices for K copies of the observation with Gaussian
noise of standard deviation sigma on the continuous entries (BVREnv._NOISY), the recurrent state being the same.
Reports, per sigma, the share of decisions whose command changes by more than 5 deg of heading, 2 deg of climb or
20 ft/s of speed in any of the K copies (a discrete choice flip always does; works for both action modes), the mean
largest command change, and (discrete policies)
the margin (top probability minus the runner-up) of those three choices: the share of decisions with a margin under
0.05 and 0.2 (a choice near a tie flips on small differences).
    python renders/lag_transfer/robust/scripts/decision_sensitivity.py <config> <exp>/<episode> [fights=500] [key=value ...]
key=value pairs are config overrides. Appends to robust/results/decision_sensitivity.txt.
"""
import glob
import os
import sys
import torch
import yaml

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, ROOT)
from envs.bvr_env import BVREnv, _ControlPolicyArgs  # noqa: E402
from algorithms.ppo.ppo_actor import PPOActor  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, 'renders', 'lag_transfer', 'scripts'))
from compare_fights import sticky_choices  # noqa: E402

CONFIG, SPEC = sys.argv[1], sys.argv[2]
opts = {k: yaml.safe_load(v) for k, v in (a.split('=', 1) for a in sys.argv[3:] if '=' in a)}
FIGHTS = int(opts.pop('fights', 500))
STICK = float(opts.pop('stick', 0.0))     # decision commitment margin (compare_fights.sticky_choices)
SIGMAS = (0.001, 0.01, 0.03)
K = 4
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def main():
    torch.manual_seed(0)
    env = BVREnv(num_envs=FIGHTS, config=CONFIG, random_seed=11, device=DEV, overrides=opts)
    obs = env.reset()
    exp, ep = SPEC.split('/')
    run = sorted(glob.glob(f'{ROOT}/scripts/runs/*_BVR_*_ppo_{exp}'))[-1]
    actor = PPOActor(_ControlPolicyArgs(), env.observation_space, env.action_space, device=torch.device(DEV))
    actor.load_state_dict(torch.load(f'{run}/episode_{ep}/actor_latest.pt', map_location=DEV))
    actor.eval()
    L = len(env.learner)
    rnn = torch.zeros((L, 1, 128), device=DEV)
    masks = torch.ones((L, 1), device=DEV)
    idx = torch.tensor(env._NOISY, device=DEV)
    heads = env.action_space.nvec.tolist() if not env.continuous else None
    flips = {s: 0 for s in SIGMAS}
    dsum = {s: torch.zeros(3, device=DEV) for s in SIGMAS}
    margins, total = [], 0
    done_once = torch.zeros(env.num_envs, dtype=torch.bool, device=DEV)

    prev = [None]

    H = torch.tensor(env.config.heading_offsets_deg, dtype=torch.float32, device=DEV)
    C = torch.tensor(env.config.climb_angles_deg, dtype=torch.float32, device=DEV)
    V = env.speeds.float()

    def commands(a):
        """Heading offset (deg), climb angle (deg), speed (ft/s) commanded by an action of either mode."""
        if env.continuous:
            a = a.clamp(-1, 1)
            return torch.stack((a[:, 0] * 180, a[:, 1] * C.abs().max(), V.min() + (a[:, 2] + 1) / 2 * (V.max() - V.min())), -1)
        return torch.stack((H[a[:, 0]], C[a[:, 1]], V[a[:, 2]]), -1)

    def cont_choices(o, h):
        a, _, h2 = actor(o, h, masks[:len(o)], deterministic=True)
        return a, h2

    def choices(o, h):
        x = actor.base(o)
        x, h2 = actor.rnn(x, h, masks[:len(o)])
        p = actor.act.get_probs(x)
        mar, i = [], 0
        for n in heads[:3]:                          # heading, climb, speed (launch is not used by a missile-less red)
            top = p[:, i:i + n].topk(2, dim=-1).values
            mar.append(top[:, 0] - top[:, 1])
            i += n
        full = sticky_choices(p, heads, prev[0], STICK)
        return full[:, :3], torch.stack(mar, -1).min(-1).values, h2, full

    with torch.no_grad():
        for t in range(int(env.config.max_time) + 1):
            o = env._obs()[env.learner]
            alive = env.alive[env.learner] & ~done_once.repeat_interleave(env.num_agents)
            if env.continuous:
                full, h2 = cont_choices(o, rnn)
                c0 = None
            else:
                c0, mar, h2, full = choices(o, rnn)
            cmd0 = commands(full)
            if alive.any():
                total += int(alive.sum())
                if not env.continuous:
                    margins.append(mar[alive])
                for sg in SIGMAS:
                    changed = torch.zeros_like(alive)
                    dcmd = torch.zeros((len(o), 3), device=DEV)
                    for _ in range(K):
                        on = o.clone()
                        on[:, idx] += torch.randn((len(o), len(idx)), device=DEV) * sg
                        on[:, 22:27] = torch.where(o[:, 21:22] > 0.5, on[:, 22:27], o[:, 22:27])
                        on[:, 29] = torch.where(o[:, 28] > 0.5, on[:, 29], o[:, 29])
                        if env.continuous:
                            fn, _ = cont_choices(on, rnn)
                        else:
                            _, _, _, fn = choices(on, rnn)
                        d = (commands(fn) - cmd0).abs()
                        d[:, 0] = torch.remainder(d[:, 0] + 180, 360) - 180
                        d = d.abs()
                        dcmd = torch.maximum(dcmd, d)
                        # a command change that matters: heading 5 deg, climb 2 deg, speed 20 ft/s
                        changed |= (d[:, 0] > 5) | (d[:, 1] > 2) | (d[:, 2] > 20)
                    flips[sg] += int((changed & alive).sum())
                    dsum[sg] += dcmd[alive].sum(0)
            rnn = h2
            prev[0] = full
            _, _, done, _, _, _ = env.step(full)
            ended = done.view(env.num_envs, -1)[:, 0] if done.dim() else done
            done_once |= ended.bool()
            if done_once.all():
                break
    m = torch.cat(margins) if margins else torch.full((1,), float('nan'))
    st = env.pop_stats()
    perf = (f" | hits/launch {100 * st.get('bvr/hits per launch', float('nan')):.2f}% shot down {100 * st.get('bvr/shot down', float('nan')):.2f}%"
            f" out of limits {100 * st.get('bvr/flew out of limits', float('nan')):.2f}%")
    line = (f"{CONFIG:18s} {SPEC:22s} stick={STICK:g} {opts or ''} fights={FIGHTS} decisions={total} | " +
            ' '.join(f"change@{s:g} {100 * flips[s] / total:.2f}%" for s in SIGMAS) + ' | mean largest |d cmd| (hdg deg, climb deg, speed ft/s): ' +
            ' '.join(f"@{s:g} " + '/'.join(f'{x:.2f}' for x in (dsum[s] / total).tolist()) for s in SIGMAS) +
            f" | margin<0.05 {100 * float((m < 0.05).float().mean()):.2f}% margin<0.2 {100 * float((m < 0.2).float().mean()):.2f}%"
            f" median margin {float(m.median()):.3f}" + perf)
    print(line)
    with open(os.path.join(os.path.dirname(HERE), 'results', 'decision_sensitivity.txt'), 'a') as f:
        f.write(line + '\n')


if __name__ == '__main__':
    main()
