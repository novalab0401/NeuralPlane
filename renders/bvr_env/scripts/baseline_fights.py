"""
What happens in the BVR env before any training: fights flown by simple stand-in policies.

    python renders/bvr_env/scripts/baseline_fights.py [config ...]     (default: all three bvr configs)
For each config, three pairings are flown for 300 decisions (seconds) in 1000 parallel fights:
    random  : every option drawn at random each second (what an untrained policy does)
    rule    : fly straight at the enemy and launch inside a range drawn per fight (BVREnv.scripted_action)
    hold    : fly straight at the enemy and never launch
The table gives how the fights ended and how the missiles did.
"""
import os
import sys
import torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', '..'))
sys.path.insert(0, ROOT)
from envs.bvr_env import BVREnv  # noqa: E402

DEV, E, STEPS = 'cuda:0', 1000, 300


def policy(env, kind):
    n = len(env.learner)
    if kind == 'random':
        return torch.stack([torch.randint(0, int(k), (n,), device=DEV) for k in env.action_space.nvec], dim=-1)
    a = env.scripted_action()[env.learner]
    if kind == 'hold':
        a[:, 3] = 0
    return a


for config in sys.argv[1:] or ['bvr_dodge', 'bvr_selfplay', 'bvr_selfplay_radar']:
    print(f"\n=== {config} ===")
    for kind in ('random', 'rule', 'hold'):
        env = BVREnv(num_envs=E, config=config, random_seed=0, device=DEV)
        if kind == 'hold' and (env.opponent == 'self' or env.config.missiles[0] == 0):
            continue                       # nobody would launch, or red has nothing to launch: nothing new to see
        env.reset()
        reward = torch.zeros(len(env.learner), device=DEV)
        for _ in range(STEPS):
            _, r, _, _, _, _ = env.step(policy(env, kind))
            reward += r
        st = env.pop_stats()
        fights = st.pop('bvr/fights')
        who = 'red' if env.opponent != 'self' else 'both'
        print(f"\n{who} flown by '{kind}'" + ("" if env.opponent == 'self' else ", blue by the rule") + f": {fights:.0f} fights, "
              f"reward per fight and agent {reward.sum() / fights / env.num_agents:.1f}")
        for k, v in sorted(st.items()):
            print(f"    {k[4:]:28s} {v:8.3f}")
