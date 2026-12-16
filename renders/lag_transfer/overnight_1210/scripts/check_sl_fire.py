"""
Checks of the supervised fire-control plumbing (WORKLOG section 20), with the runner's own sl_record():
 1) every stored launch state is one where the shooter could launch (obs 9 'can launch' = 1) and chose to (action 3 = 1)
 2) the labelled hit rate equals an independent count: missiles of the learner that reached HIT / reached HIT or MISS,
    counted from missile status transitions with the fight restarts caught (as eval_attack.py does)
 3) the fire head is out of the PPO log-probability with --sl-fire, and nothing changes without it
"""
import os, sys, types
import numpy as np
import torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..'))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'runner'))
from envs.bvr_env import BVREnv, MissileModel, _ControlPolicyArgs
from algorithms.ppo.ppo_actor import PPOActor
from algorithms.utils.sl_memory import SLFireMemory
from F16sim_runner import F16SimRunner

dev = torch.device('cuda:0')
for opp in ('scripted', 'self'):
    env = BVREnv(num_envs=400, config='bvr_attack_bt', random_seed=5, device='cuda:0', overrides={'opponent': opp, 'missiles': [4, 4]})
    obs = env.reset()
    env.sl_track = True
    args = _ControlPolicyArgs()
    actor = PPOActor(args, env.observation_space, env.action_space, device=dev)
    runs = sorted(__import__('glob').glob(f'{ROOT}/scripts/runs/*_BVR_*_ppo_bvr_attack_bt'))
    actor.load_state_dict(torch.load(f'{runs[-1]}/episode_40/actor_latest.pt', map_location=dev))
    L = len(env.learner)
    mem = SLFireMemory(100000, obs.shape[-1], (1, 128), env.n * env.M, dev)
    N, A = (400, 2) if opp == 'self' else (400, 1)
    fake = types.SimpleNamespace(buffer=types.SimpleNamespace(), sl_memory=mem, device=dev,
                                 envs=types.SimpleNamespace(gpu_vec_env=env))
    h = torch.zeros((L, 1, 128), device=dev)
    masks = np.ones((N, A, 1), np.float32)
    chose = []
    # independent count of the learner's missiles
    learner_slot = (env.row_to_learner[env.slot_owner] >= 0)
    prev = env.missiles.status.clone(); n_hit = n_done = 0
    orig = env._reset
    def _reset(mask):
        global n_hit, n_done
        st = env.missiles.status
        d = learner_slot & (prev == MissileModel.LAUNCHED) & ((st == MissileModel.HIT) | (st == MissileModel.MISS))
        n_hit_ = int((d & (st == MissileModel.HIT)).sum()); n_done_ = int(d.sum())
        counts[0] += n_hit_; counts[1] += n_done_
        prev[d] = st[d]
        orig(mask)
        prev[mask.repeat_interleave(2).repeat_interleave(env.M)] = MissileModel.INACTIVE
    counts = [0, 0]
    env._reset = _reset
    for t in range(200):
        o = obs
        with torch.no_grad():
            a, _, h2 = actor(o, h, torch.ones((L, 1), device=dev))
        fake.buffer.obs = o.cpu().numpy().reshape(1, N, A, -1)
        fake.buffer.rnn_states_actor = h.cpu().numpy().reshape(1, N, A, 1, 128)
        fake.buffer.masks = masks.reshape(1, N, A, 1)
        before = env.missiles.status.clone()
        obs, r, d, *_ = env.step(a.long())
        st = env.missiles.status
        lau = learner_slot & (before == MissileModel.INACTIVE) & (st != MissileModel.INACTIVE)
        prev[lau] = MissileModel.LAUNCHED
        dd = learner_slot & (prev == MissileModel.LAUNCHED) & ((st == MissileModel.HIT) | (st == MissileModel.MISS))
        counts[0] += int((dd & (st == MissileModel.HIT)).sum()); counts[1] += int(dd.sum()); prev[dd] = st[dd]
        ns, ni = env.sl_events[:2]
        chose.append(a[ni, 3].cpu())
        F16SimRunner.sl_record(fake, 0)
        h = h2 * (~d).float().view(-1, 1, 1)
    can = mem.obs[:mem.size, 9]
    print(f'{opp}: labelled {mem.size}, hit rate {mem.y[:mem.size].mean():.4f} | independent count {counts[1]} launches resolved, '
          f'hit rate {counts[0] / max(counts[1], 1):.4f} | stored states with can_launch=1: {(can > 0.5).float().mean():.3f} | '
          f'launch action chosen at stored launches: {torch.cat(chose).float().mean():.3f}')

# 3) log-probabilities
env = BVREnv(num_envs=64, config='bvr_attack_bt', random_seed=1, device='cuda:0')
o = env.reset()
a1 = PPOActor(_ControlPolicyArgs(), env.observation_space, env.action_space, device=dev)
class A2(_ControlPolicyArgs): sl_fire = True
a2 = PPOActor(A2(), env.observation_space, env.action_space, device=dev); a2.load_state_dict(a1.state_dict())
h = torch.zeros((64, 1, 128), device=dev); m = torch.ones((64, 1), device=dev)
act = torch.stack([torch.randint(0, int(k), (64,)) for k in env.action_space.nvec], -1).to(dev).float()
lp1, e1 = a1.evaluate_actions(o, h, act, m); lp2, e2 = a2.evaluate_actions(o, h, act, m)
x = a1.rnn(a1.base(o), h, m)[0]; x = a1.act.mlp(x)
fd = a1.act.action_outs[-1](x)
print('logprob(all) - logprob(sl_fire) == logprob(fire head):', torch.allclose(lp1 - lp2, fd.log_probs(act[:, 3:4].long()), atol=1e-5),
      '| softmax(fire_logits) matches head probs:', torch.allclose(torch.softmax(a2.fire_logits(o, h, m), -1), fd.probs, atol=1e-6))  # (Categorical.logits are normalized)
