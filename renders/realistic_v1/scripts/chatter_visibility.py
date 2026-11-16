"""How much of the elevator chatter shows up in the aircraft attitude (what Tacview draws)?
High-frequency part = signal minus its 0.2 s moving average. CPU, deterministic, final policy."""
import contextlib, io, sys
import numpy as np
import torch
ROOT = '/home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane'
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + '/renders/analysis_report/scripts')
from envs.control_env import ControlEnv
from algorithms.ppo.ppo_actor import PPOActor
from eval_robust import Args

CKPT = ROOT + '/scripts/runs/2026-11-13_19-50-43_Control_control_realistic_F16_ppo_realistic_v1_cont/episode_49'
N, STEPS = 100, 400
torch.set_num_threads(4)
env = ControlEnv(num_envs=N, config='control_realistic', model='F16', random_seed=7, device='cpu')
pol = PPOActor(Args(), env.observation_space, env.action_space, device=torch.device('cpu'))
pol.load_state_dict(torch.load(CKPT + '/actor_latest.pt', map_location='cpu')); pol.eval()
obs = env.reset(); rnn = torch.zeros((N, 1, 128)); masks = torch.ones((N, 1))
el, pitch, roll, alive = [], [], [], np.ones(N, bool)
with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
    for t in range(STEPS):
        a, _, rnn = pol(obs, rnn, masks, deterministic=True)
        obs, r, done, bad, _, _ = env.step(a)
        r_, p_, _ = env.model.get_posture()
        el.append(env.model.u[:, 1].numpy().copy()); pitch.append(np.degrees(p_.numpy())); roll.append(np.degrees(r_.numpy()))
        alive &= ~(done | bad).view(-1).numpy()  # keep aircraft still in their first episode
el, pitch, roll = (np.array(x)[:, alive] for x in (el, pitch, roll))
k = 10  # 0.2 s
def hf(x):
    s = np.apply_along_axis(lambda c: np.convolve(c, np.ones(k) / k, mode='valid'), 0, x)
    return x[k // 2: k // 2 + len(s)] - s
print(f'{alive.sum()} aircraft flew all {STEPS * 0.02:.0f} s without finishing')
for name, x in (('elevator', el), ('pitch', pitch), ('roll', roll)):
    h = hf(x[25:])
    print(f'{name:8s}: high-frequency RMS {np.sqrt((h ** 2).mean()):.4f} deg, peak-to-peak (median per aircraft) '
          f'{np.median(h.max(0) - h.min(0)):.4f} deg')
