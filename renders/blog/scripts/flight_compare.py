"""Fly the same 4 flights as renders/realistic_v1/scripts/flight_data.py (seed 7) with a later policy and record flight 4.

Usage: python flight_compare.py   -> ../data/flight4_compare.csv (v1 cont/49 from the saved CSV + final/100 flown here)
final/100 decides every 10 sim steps (0.2 s) with the command low-pass filter 0.3, as in its training env.
"""
import contextlib
import glob
import io
import sys
import numpy as np
import pandas as pd
import torch
ROOT = '/home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane'
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + '/renders/analysis_report/scripts')
from envs.control_env import ControlEnv
from algorithms.ppo.ppo_actor import PPOActor
from eval_robust import Args

N, SEED, DT, K, LP = 4, 7, 0.02, 10, 0.3
CKPT = sorted(glob.glob(ROOT + '/scripts/runs/*_ppo_final_lp'))[-1] + '/episode_100'
torch.set_num_threads(2)
# same construction order as flight_data.py, so the random initial states and targets match
env = ControlEnv(num_envs=N, config='control_realistic', model='F16', random_seed=SEED, device='cpu')
pol = PPOActor(Args(), env.observation_space, env.action_space, device=torch.device('cpu'))
pol.load_state_dict(torch.load(CKPT + '/actor_latest.pt', map_location='cpu'))
pol.eval()
obs = env.reset()
tgt = (np.degrees(env.task.target_pitch.numpy()), np.degrees(env.task.target_heading.numpy()), env.task.target_vt.numpy())
print('targets pitch', tgt[0].round(1), 'heading', tgt[1].round(1), 'vt', tgt[2].round(1))
rnn = torch.zeros((N, 1, 128))
masks = torch.ones((N, 1))
a = None
rows = [[] for _ in range(N)]
active = np.ones(N, bool)
result = [None] * N
with torch.no_grad():
    for t in range(2500):
        if t % K == 0:
            a_new, _, rnn = pol(obs, rnn, masks, deterministic=True)
            a_new = a_new.clamp(-1, 1)
            if a is not None:
                a_new[:, 1:4] = a[:, 1:4] + LP * (a_new[:, 1:4] - a[:, 1:4])
            a = a_new
        with contextlib.redirect_stdout(io.StringIO()):
            obs, r, done, bad, _, _ = env.step(a)
        s, u = env.model.s.numpy(), env.model.u.numpy()
        for i in np.nonzero(active)[0]:
            rows[i].append([(t + 1) * DT, u[i, 1], np.degrees(s[i, 7]), s[i, 2], s[i, 6], u[i, 0]])
            if done.view(-1)[i] or bad.view(-1)[i]:
                active[i] = False
                result[i] = ('success' if done.view(-1)[i] else 'failure', round((t + 1) * DT, 2))
        if not active.any():
            break
print('results', result)
cols = ['time_s', 'elevator_deg', 'alpha_deg', 'altitude_ft', 'vt_fts', 'thrust_lbs']
new = pd.DataFrame(rows[3], columns=cols)
new.insert(0, 'policy', 'final/100')
old = pd.read_csv(ROOT + '/renders/realistic_v1/data/flight4.csv')[cols]
old.insert(0, 'policy', 'v1')
pd.concat([old, new]).to_csv(ROOT + '/renders/blog/data/flight4_compare.csv', index=False, float_format='%.5g')
g = 32.174
for name, d in (('v1', old), ('final/100', new)):
    eh = d.altitude_ft + d.vt_fts ** 2 / (2 * g)
    de = np.diff(d.elevator_deg.values); sg = np.sign(de)
    rev = ((sg[1:] * sg[:-1]) < 0) & (np.abs(de[1:]) > 0.05) & (np.abs(de[:-1]) > 0.05)
    print(name, 'time', d.time_s.iloc[-1], 'max alpha', round(d.alpha_deg.max(), 1), 'energy drop', round(eh.iloc[0] - eh.min()),
          'min vt', round(d.vt_fts.min()), 'elev reversals/s', round(rev.sum() / d.time_s.iloc[-1], 1))
