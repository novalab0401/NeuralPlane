"""
Team reward of the 2v2 plan, 2026-12-17 (Notion "편대 BVR 공중전 연구 계획", Q4): both aircraft of a flight learn from
the same reward, the flight's mean of its members' own rewards (team_reward_share: 1.0). Own rewards stay in env._rew
for diagnosis.

2v2 fights with random actions (launch 15%) at 30-60 km so kills, evasions and deaths happen. At every decision:
the two members of each flight get the same reward, and it equals the mean of their own rewards. The check also counts
the decisions where the two own rewards differed, so it is known to have tested something.

    python renders/bvr_team/scripts/check_team_reward.py [fights=256] [decisions=200] [device=cuda:0]
"""
import os
import sys
import torch

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'envs'))
from bvr_team_env import BVRTeamEnv  # noqa: E402

opts = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
N, STEPS, DEV = int(opts.get('fights', 256)), int(opts.get('decisions', 200)), opts.get('device', 'cuda:0')


def main():
    env = BVRTeamEnv(N, 'bvr_team', random_seed=9, device=DEV,
                     overrides=dict(opponent='self', init_range_km=[30, 60], max_time=300))
    share = float(env.config.team_reward_share)
    env.reset()
    g = torch.Generator().manual_seed(13)
    nvec = env.action_space.nvec
    worst_mate = worst_mean = 0.0
    differed = nonzero = 0
    for _ in range(STEPS):
        act = torch.stack([torch.randint(0, int(v), (env.n,), generator=g) for v in nvec], -1)
        act[:, 3] = (torch.rand(env.n, generator=g) < 0.15).long()
        _, r, _, _, _, _ = env.step(act.to(DEV))
        own = env._rew.view(-1, env.k)                                  # (flights, k) own rewards
        got = r.view(-1, env.k)                                         # learner = every row with opponent: self
        worst_mate = max(worst_mate, (got - got[:, :1]).abs().max().item())
        worst_mean = max(worst_mean, (got - own.mean(dim=1, keepdim=True)).abs().max().item())
        differed += int((own != own[:, :1]).any(dim=1).sum())
        nonzero += int((own != 0).any(dim=1).sum())
    ok = share == 1.0 and worst_mate == 0.0 and worst_mean < 1e-4 and differed > 0
    lines = [f'check_team_reward: {N} 2v2 fights x {STEPS} decisions, random actions (launch 15%), team_reward_share {share:g}',
             f'flight-decisions with any own reward: {nonzero}; with the two own rewards different: {differed}',
             f'largest gap between flight members\' rewards: {worst_mate:.3g}; largest gap to the flight mean of own rewards: {worst_mean:.3g}',
             'RESULT: ' + ('PASS' if ok else 'FAIL')]
    text = '\n'.join(lines)
    print(text)
    open(os.path.join(HERE, '..', 'results', 'check_team_reward.txt'), 'w').write(text + '\n')


if __name__ == '__main__':
    main()
