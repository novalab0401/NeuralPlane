"""
Week 1, step 1 of the 2v2 plan (Notion "편대 BVR 공중전 연구 계획", 5.2): does BVRTeamEnv with team_size 1 fly exactly
what BVREnv flies? Both get the same config (bvr_team.yaml with the 1v1 overrides below), the same seed and the same
random actions for every aircraft (opponent self: the "policy" flies both sides), on the same device. Reports the largest
difference of the aircraft states, missiles, alive flags, rewards and fight outcomes over the run.

    python renders/bvr_team/scripts/check_1v1_equivalence.py [fights=64] [decisions=300] [radar=1] [device=cuda:0]
"""
import os
import sys
import torch

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'envs'))
from bvr_env import BVREnv  # noqa: E402
from bvr_team_env import BVRTeamEnv  # noqa: E402

opts = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
N, STEPS = int(opts.get('fights', 64)), int(opts.get('decisions', 300))
RADAR, DEV = bool(int(opts.get('radar', 1))), opts.get('device', 'cuda:0')
OVR = dict(team_size=1, init_range_km=[30, 60], max_time=300, opponent='self', enemy_info='full', red_enemy_info='full', radar=RADAR,
           missiles=[4, 4], obs_noise_std=0.0)


def main():
    a = BVREnv(N, 'bvr_team', random_seed=3, device=DEV, overrides=OVR)
    b = BVRTeamEnv(N, 'bvr_team', random_seed=3, device=DEV, overrides=OVR)
    a.reset(), b.reset()
    g = torch.Generator().manual_seed(11)
    worst = dict(state=0.0, missile=0.0, reward=0.0)
    alive_diff = outcome_diff = 0
    ends = 0
    nvec = a.action_space.nvec
    for i in range(STEPS):
        act = torch.stack([torch.randint(0, int(v), (a.n,), generator=g) for v in nvec], -1)
        act[:, 3] = (torch.rand(a.n, generator=g) < 0.15).long()        # launch now and then
        act = act.to(DEV)
        _, ra, _, _, _, _ = a.step(act)
        _, rb, _, _, _, _ = b.step(torch.cat((act, torch.zeros_like(act[:, :1])), -1))
        worst['state'] = max(worst['state'], (a.model.s - b.model.s).abs().max().item())
        worst['missile'] = max(worst['missile'], (a.missiles.pos - b.missiles.pos).abs().max().item())
        worst['reward'] = max(worst['reward'], (ra - rb).abs().max().item())
        alive_diff += int((a.alive != b.alive).sum())
        outcome_diff += int((a.outcome != b.outcome).sum())
        ends += int((a.outcome > 0).sum())
    sa, sb = a.pop_stats(), b.pop_stats()
    lines = [f'check_1v1_equivalence: {N} fights x {STEPS} decisions, radar {RADAR}, device {DEV}, random actions (launch 15%)',
             f'largest |BVREnv - BVRTeamEnv(team_size 1)|: aircraft state {worst["state"]:.3g}, missile position {worst["missile"]:.3g} m, '
             f'reward {worst["reward"]:.3g}',
             f'alive flags differing (summed over decisions): {alive_diff}; fight outcomes differing: {outcome_diff}; fights ended: {ends}',
             'stats BVREnv    : ' + ', '.join(f'{k[4:]} {v:.3f}' for k, v in sa.items() if k in ('bvr/fights', 'bvr/shot down', 'bvr/hits per launch', 'bvr/fight length (s)')),
             'stats BVRTeamEnv: ' + ', '.join(f'{k[4:]} {v:.3f}' for k, v in sb.items() if k in ('bvr/fights', 'bvr/shot down', 'bvr/hits per launch', 'bvr/fight length (s)'))]
    same = worst['state'] == 0 and worst['missile'] == 0 and worst['reward'] == 0 and alive_diff == 0 and outcome_diff == 0
    lines.append('RESULT: ' + ('IDENTICAL' if same else 'DIFFERENT'))
    text = '\n'.join(lines)
    print(text)
    out = os.path.join(HERE, '..', 'results', f'check_1v1_equivalence_radar{int(RADAR)}.txt')
    open(out, 'w').write(text + '\n')


if __name__ == '__main__':
    main()
