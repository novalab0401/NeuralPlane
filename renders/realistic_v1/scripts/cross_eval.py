"""Cross-evaluate {old, new} policy x {old, new} task on CPU: success rate and reward per episode."""
import contextlib
import io
import sys
import time
import numpy as np
import torch
ROOT = '/home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane'
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + '/renders/analysis_report/scripts')
from envs.control_env import ControlEnv
from algorithms.ppo.ppo_actor import PPOActor
from eval_robust import Args

torch.set_num_threads(4)
POLICIES = {
    'old (ep2499, 2.25B)': ROOT + '/scripts/runs/2026-11-10_19-52-40_Control_control_F16_ppo_v1/episode_2499',
    'new (ep30, ~186M)': ROOT + '/scripts/runs/2026-11-13_14-56-13_Control_control_realistic_F16_ppo_realistic_v1/episode_30',
}
TASKS = {'old task': 'control', 'new task': 'control_realistic'}
N, STEPS, SEED = 200, 3000, 42


def evaluate(ckpt, config):
    env = ControlEnv(num_envs=N, config=config, model='F16', random_seed=SEED, device='cpu')
    pol = PPOActor(Args(), env.observation_space, env.action_space, device=torch.device('cpu'))
    pol.load_state_dict(torch.load(ckpt + '/actor_latest.pt', map_location='cpu'))
    pol.eval()
    obs = env.reset()
    rnn = torch.zeros((N, 1, 128))
    masks = torch.ones((N, 1))
    ok = fail = 0
    total_r = 0.0
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        for t in range(STEPS):
            a, _, rnn = pol(obs, rnn, masks, deterministic=True)
            obs, r, done, bad, _, _ = env.step(a)
            fin = (done | bad).bool()
            rnn[fin] = 0
            ok += int(done.sum()); fail += int(bad.sum())
            total_r += float(r.sum())
    return ok / (ok + fail), total_r / (ok + fail), ok + fail


runs = [('old (ep2499, 2.25B)', 'old task'), ('old (ep2499, 2.25B)', 'new task'), ('new (ep30, ~186M)', 'new task')]
for p, t in runs:
    s = time.time()
    sr, rew, n = evaluate(POLICIES[p], TASKS[t])
    print(f'{p:22s} on {t:9s}: success {sr * 100:5.1f}%  reward/episode {rew:8.1f}  episodes {n:4d}  ({time.time() - s:.0f}s)',
          flush=True)
