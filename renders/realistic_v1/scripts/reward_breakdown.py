"""Split reward per episode into the +-200 event and the accumulated posture penalty (CPU, deterministic)."""
import contextlib, glob, io, sys
import numpy as np
import torch
ROOT = '/home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane'
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + '/renders/analysis_report/scripts')
from envs.control_env import ControlEnv
from algorithms.ppo.ppo_actor import PPOActor
from eval_robust import Args

CKPT = sys.argv[1]
N, STEPS, SEED = 200, 3000, 42
torch.set_num_threads(4)
env = ControlEnv(num_envs=N, config='control_realistic', model='F16', random_seed=SEED, device='cpu')
pol = PPOActor(Args(), env.observation_space, env.action_space, device=torch.device('cpu'))
pol.load_state_dict(torch.load(CKPT + '/actor_latest.pt', map_location='cpu')); pol.eval()
obs = env.reset(); rnn = torch.zeros((N, 1, 128)); masks = torch.ones((N, 1))
pen = torch.zeros(N); length = torch.zeros(N); first = torch.zeros(N)
eps = []  # (success, penalty, steps, initial penalty per step)
with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
    for t in range(STEPS):
        a, _, rnn = pol(obs, rnn, masks, deterministic=True)
        obs, r, done, bad, _, _ = env.step(a)
        r = r.view(-1); done = done.view(-1).bool(); bad = bad.view(-1).bool()
        posture = r - 200 * done.float() + 200 * bad.float()
        first = torch.where(length == 0, posture, first)
        pen += posture; length += 1
        fin = done | bad
        for i in torch.nonzero(fin).view(-1).tolist():
            eps.append((bool(done[i]), float(pen[i]), int(length[i]), float(first[i])))
        pen[fin] = 0; length[fin] = 0; rnn[fin] = 0
ok = np.array([e[0] for e in eps]); p = np.array([e[1] for e in eps]); L = np.array([e[2] for e in eps])
f0 = np.array([e[3] for e in eps])
tot = np.where(ok, 200, -200) + p
print(f'{CKPT.split("/")[-2][-20:]}/{CKPT.split("/")[-1]}: {len(eps)} episodes, success {ok.mean()*100:.1f}%')
print(f'mean reward/episode {tot.mean():.1f}')
print(f'  success: mean penalty {p[ok].mean():.1f} (median {np.median(p[ok]):.1f}), mean {L[ok].mean()*0.02:.1f} s')
print(f'  failure: mean penalty {p[~ok].mean():.1f}, mean {L[~ok].mean()*0.02:.1f} s')
print(f'  initial penalty per step of successful episodes: mean {f0[ok].mean():.4f}')
print(f'share lost: to failures {(200*2*(~ok).sum())/len(eps):.1f} + failure penalties {-p[~ok].sum()/len(eps):.1f}'
      f' + success penalties {-p[ok].sum()/len(eps):.1f}')
