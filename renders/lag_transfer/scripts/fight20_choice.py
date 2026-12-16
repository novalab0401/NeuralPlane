"""Why did R4/40 fight 20 part from LAG at 75 s? (user question 2026-12-16)

Reads the two saved 60 Hz recordings of the same 40 fights (seed 3), one flown on lag_f16 and one on LAG's JSBSim:
  video3d/rec60_bvr_attack_bt_bvr_r4_slfire_bt7-40_{lag_f16,jsbsim}_seed3_n40.npz
Each holds the observation of every aircraft at every 1 s pilot decision (dobs). The trained policy (bvr_r4_slfire_bt7
episode 40, recurrent) is replayed on each recording's observations exactly as compare_fights.make_pilot calls it
(masks 1, deterministic = most probable choice per head), and its heading-head probabilities are printed around the
first decision that differs. Nothing is re-flown.

    python renders/lag_transfer/scripts/fight20_choice.py [fight=20]
Writes renders/lag_transfer/results/fight20_choice.txt (or fight<k>_choice.txt).
"""
import glob
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, ROOT)
from envs.bvr_env import BVREnv, _ControlPolicyArgs  # noqa: E402
from algorithms.ppo.ppo_actor import PPOActor  # noqa: E402

args = dict(a.split('=', 1) for a in sys.argv[1:])
FIGHT = int(args.get('fight', 20))
V = os.path.join(HERE, '..', 'video3d')
REC = {k: np.load(os.path.join(V, f'rec60_bvr_attack_bt_bvr_r4_slfire_bt7-40_{k}_seed3_n40.npz'), allow_pickle=True)
       for k in ('lag_f16', 'jsbsim')}
OUT = os.path.join(HERE, '..', 'results', f'fight{FIGHT}_choice.txt')
lines = []


def say(s=''):
    print(s)
    lines.append(s)


env = BVREnv(num_envs=1, config='bvr_attack_bt', random_seed=3, device='cpu',
             overrides=dict(aircraft_model='lag_f16', controller='fcs'))
run = sorted(glob.glob(f'{ROOT}/scripts/runs/*_BVR_*_ppo_bvr_r4_slfire_bt7'))[-1]
actor = PPOActor(_ControlPolicyArgs(), env.observation_space, env.action_space, device=torch.device('cpu'))
actor.load_state_dict(torch.load(f'{run}/episode_40/actor_latest.pt', map_location='cpu'))
actor.eval()
nvec = env.action_space.nvec.tolist()
H = REC['lag_f16']['heading_offsets_deg'].tolist()
C = REC['lag_f16']['climb_angles_deg'].tolist()
S = REC['lag_f16']['speeds_fps'].tolist()


def replay(r):
    learner = r['learner']
    obs = torch.tensor(r['dobs'][:, learner])           # decisions x fights x obs
    h = torch.zeros((len(learner), 1, 128))
    probs, acts = [], []
    with torch.no_grad():
        for t in range(len(obs)):
            x = actor.base(obs[t])
            x, h = actor.rnn(x, h, torch.ones((len(learner), 1)))
            p = actor.act.get_probs(x)[FIGHT].numpy()
            heads = np.split(p, np.cumsum(nvec)[:-1])
            probs.append(heads)
            acts.append([int(np.argmax(q)) for q in heads])
    return obs[:, FIGHT].numpy(), probs, np.array(acts)


O, P, A = {}, {}, {}
for k, r in REC.items():
    O[k], P[k], A[k] = replay(r)
red = int(REC['lag_f16']['learner'][FIGHT])
dstep = REC['lag_f16']['dstep']

# check: the replayed choice equals the recorded action of the red aircraft (recorded on the sim steps after the decision)
for k, r in REC.items():
    rec_act = r['act'][:, red]
    T = min(len(A[k]), len(r['dstep']) - 1)
    ok = sum(np.array_equal(rec_act[r['dstep'][t]], A[k][t, :3]) for t in range(T))
    say(f'check {k}: replayed choice = recorded action at {ok}/{T} decisions')

n = min(len(A['lag_f16']), len(A['jsbsim']))
diff = [t for t in range(n) if not np.array_equal(A['lag_f16'][t], A['jsbsim'][t])]
t0 = diff[0]
say(f'\nfight {FIGHT} (red = aircraft {red}, the trained policy): first decision with a different choice: t = {t0} s')
say('obs difference (largest |lag_f16 - LAG| over the 32 inputs) and position gap at each decision before it:')
for t in range(max(0, t0 - 6), t0 + 1):
    s1 = REC['lag_f16']['s'][dstep[t], red]
    s2 = REC['jsbsim']['s'][REC['jsbsim']['dstep'][t], red]
    dpos = np.linalg.norm(s1[:2] - s2[:2])                   # north, east in metres (pymap3d NED)
    say(f'  t {t:3d} s: obs diff {np.abs(O["lag_f16"][t] - O["jsbsim"][t]).max():.2e}, '
        f'horizontal position gap {dpos:.3f} m')

say('\nheading head (fly this many degrees off the enemy direction): probability per choice')
say('  t (s) | sim     | ' + ' | '.join(f'{h:+4d}' for h in H) + ' | chosen')
for t in range(max(0, t0 - 3), min(n, t0 + 3)):
    for k in ('lag_f16', 'jsbsim'):
        p = P[k][t][0]
        say(f'  {t:5d} | {k:7s} | ' + ' | '.join(f'{x:4.2f}' for x in p) + f' | {H[int(np.argmax(p))]:+d} deg')
for k in ('lag_f16', 'jsbsim'):
    p = np.sort(P[k][t0][0])[::-1]
    say(f'  at t = {t0} s, {k}: top two {p[0]:.3f} vs {p[1]:.3f} (margin {p[0] - p[1]:.3f})')
say('\nfull choice at the first different decision (heading, climb, speed, fire):')
for k in ('lag_f16', 'jsbsim'):
    a = A[k][t0]
    pf = P[k][t0][3][1] if len(nvec) > 3 else float('nan')
    say(f'  {k:7s}: heading {H[a[0]]:+d} deg, climb {C[a[1]]:+d} deg, speed {S[a[2]]} ft/s, P(fire) {pf:.3f}')
say(f'\ndecisions after t0 with a different heading choice (to decision {n - 1}): '
    f'{np.mean(A["lag_f16"][t0:, 0] != A["jsbsim"][t0:, 0]):.0%}')
with open(OUT, 'w') as fh:
    fh.write('\n'.join(lines) + '\n')
print('wrote', OUT)
