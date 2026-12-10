"""
Fly the same fights on lag_f16 and LAG-JSBSim in lockstep (one decision at a time) with a trained discrete policy and,
for the chosen fight, print per decision: observation difference between the simulations, position gap, the policy's
margin between its best and second-best option per head (heading, climb, speed, launch), and whether the chosen
options differ. Stops a few decisions after the first differing choice of that fight.

    python renders/lag_transfer/robust/scripts/lockstep_margin.py <config> <exp>/<ep> [fights=40] [fight=0] [tmax=120]
"""
import glob, os, sys, types
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', 'scripts'))
import compare_fights as cf  # noqa: E402
from envs.bvr_env import BVREnv  # noqa: E402

CONFIG, SPEC = sys.argv[1:3]
opts = dict(a.split('=', 1) for a in sys.argv[3:] if '=' in a)
F, K, TMAX = int(opts.get('fights', 40)), int(opts.get('fight', 0)), int(opts.get('tmax', 120))
envs = [BVREnv(num_envs=F, config=CONFIG, random_seed=3, device='cpu', overrides=dict(aircraft_model=m, controller='fcs'))
        for m in ('lag_f16', 'jsbsim')]
for e in envs:
    e.reset()
exp, ep = SPEC.split('/')
run = sorted(glob.glob(f'{cf.ROOT}/scripts/runs/*_BVR_*_ppo_{exp}'))[-1]
actor = cf.PPOActor(cf._ControlPolicyArgs(), envs[0].observation_space, envs[0].action_space, device=torch.device('cpu'))
actor.load_state_dict(torch.load(f'{run}/episode_{ep}/actor_latest.pt', map_location='cpu'))
actor.eval()
nvec = envs[0].action_space.nvec.tolist()
rnn = [torch.zeros((len(e.learner), 1, 128)) for e in envs]
heads = ('heading', 'climb', 'speed', 'launch')
rows = [2 * K, 2 * K + 1]
print(f'{CONFIG} {SPEC}, {F} fights, fight {K}: per decision, per aircraft (red, blue): |obs diff| max, gap m, '
      'margin best-2nd per head, chosen options lag_f16 / JSBSim')
after = None
for t in range(TMAX):
    obs = [e._obs()[e.learner].cpu() for e in envs]
    acts, probs = [], []
    with torch.no_grad():
        for i in range(2):
            x = actor.base(obs[i])
            x, rnn[i] = actor.rnn(x, rnn[i], torch.ones((len(obs[i]), 1)))
            p = actor.act.get_probs(x)
            probs.append(p)
            acts.append(cf.sticky_choices(p, nvec, None, 0.0))
    pos = [e._pos_si().cpu() for e in envs]
    line, differ = [], False
    for r in rows:
        dv = (obs[0][r] - obs[1][r]).abs()
        od = dv.max().item()
        top = ','.join(str(i) for i in dv.argsort(descending=True)[:3].tolist() if dv[i] > 0)
        gap = (pos[0][r] - pos[1][r]).norm().item()
        marg, j = [], 0
        for n in nvec:
            q = probs[0][r, j:j + n].sort(descending=True).values
            marg.append((q[0] - q[1]).item())
            j += n
        same = torch.equal(acts[0][r], acts[1][r])
        differ |= not same
        line.append(f"{'RB'[r % 2]}: obs {od:.1e} [{top}] gap {gap:8.3f} m margin " + ' '.join(f'{m:.4f}' for m in marg)
                    + ('' if same else f"  DIFF {acts[0][r].tolist()} / {acts[1][r].tolist()}"))
    print(f't {t:3d} s | ' + ' | '.join(line))
    if differ and after is None:
        after = t
    if after is not None and t >= after + 3:
        break
    for i, e in enumerate(envs):
        e.step(acts[i])
