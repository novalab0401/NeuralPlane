"""Fly the same 4 flights as renders/realistic_v1/scripts/flight_data.py (seed 7) with the realistic_v1 policy
(experiment 2: v1/49, decides every 0.02 s, no filter) and append it to ../data/flight4_compare.csv as policy 'v1_49'."""
import contextlib, glob, io, sys
import numpy as np, pandas as pd, torch
ROOT = '/home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane'
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + '/renders/analysis_report/scripts')
from envs.control_env import ControlEnv
from algorithms.ppo.ppo_actor import PPOActor
from eval_robust import Args
N, SEED, DT = 4, 7, 0.02
CKPT = sorted(glob.glob(ROOT + '/scripts/runs/*_ppo_realistic_v1'))[-1] + '/episode_49'
torch.set_num_threads(2)
env = ControlEnv(num_envs=N, config='control_realistic', model='F16', random_seed=SEED, device='cpu')
pol = PPOActor(Args(), env.observation_space, env.action_space, device=torch.device('cpu'))
pol.load_state_dict(torch.load(CKPT + '/actor_latest.pt', map_location='cpu')); pol.eval()
obs = env.reset()
print('targets heading', np.degrees(env.task.target_heading.numpy()).round(1))
rnn = torch.zeros((N, 1, 128)); masks = torch.ones((N, 1))
rows = [[] for _ in range(N)]; active = np.ones(N, bool); result = [None] * N
with torch.no_grad():
    for t in range(2500):
        a, _, rnn = pol(obs, rnn, masks, deterministic=True)
        with contextlib.redirect_stdout(io.StringIO()):
            obs, r, done, bad, _, _ = env.step(a)
        s, u = env.model.s.numpy(), env.model.u.numpy()
        for i in np.nonzero(active)[0]:
            rows[i].append([(t + 1) * DT, u[i, 1], np.degrees(s[i, 7]), s[i, 2], s[i, 6], u[i, 0]])
            if done.view(-1)[i] or bad.view(-1)[i]:
                active[i] = False; result[i] = ('success' if done.view(-1)[i] else 'failure', round((t + 1) * DT, 2))
        if not active.any(): break
print('results', result)
cols = ['time_s', 'elevator_deg', 'alpha_deg', 'altitude_ft', 'vt_fts', 'thrust_lbs']
g = 32.174
d = pd.DataFrame(rows[3], columns=cols)
eh = d.altitude_ft + d.vt_fts ** 2 / (2 * g)
de = np.diff(d.elevator_deg.values); sg = np.sign(de)
rev = ((sg[1:] * sg[:-1]) < 0) & (np.abs(de[1:]) > 0.05) & (np.abs(de[:-1]) > 0.05)
print('flight4 time', d.time_s.iloc[-1], 'max alpha', round(d.alpha_deg.max(), 1), 'energy drop', round(eh.iloc[0] - eh.min()),
      'min vt', round(d.vt_fts.min()), 'elev reversals/s', round(rev.sum() / d.time_s.iloc[-1], 1))
d.insert(0, 'policy', 'v1_49')
path = ROOT + '/renders/blog/data/flight4_compare.csv'
old = pd.read_csv(path); old = old[old.policy != 'v1_49']
pd.concat([old, d]).to_csv(path, index=False, float_format='%.5g')
