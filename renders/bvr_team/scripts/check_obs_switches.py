"""
Observation switches of the 2v2 plan, 2026-12-17 (Notion "편대 BVR 공중전 연구 계획", 3.2, Exp 0-3):
  ally_state  the wingman's own state in my observation (kept on in every condition)
  ally_info   enemy tracks over the datalink (the variable link_loss degrades)
  rwr         "an enemy radar has me" in my observation (off until the plan adds an RWR)

Same hand-set geometry as check_link.py: our (blue) lead flies north, its wingman 5 km east flies east, the red (enemy)
flight 50 km east flies west. Both reds are outside the lead's radar and inside the wingman's; both reds' radars have
the lead. For each setting the lead's observation and track are checked against what the setting should give.

    python renders/bvr_team/scripts/check_obs_switches.py [fights=64] [device=cuda:0]
"""
import os
import sys
import torch

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'envs'))
from bvr_team_env import BVRTeamEnv  # noqa: E402
from check_link import place  # noqa: E402

opts = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
N, DEV = int(opts.get('fights', 64)), opts.get('device', 'cuda:0')

# observation layout for team_size 2: self 0-10, wingman 11-20, enemy 1 21-36, enemy 2 37-52, threat, my missile
WING_SHOWN, WING_LINK, WING = 11, 12, slice(11, 21)
INSIDE = (21 + 14, 37 + 14)


def run(name, overrides, expect):
    env = BVRTeamEnv(N, 'bvr_team', random_seed=5, device=DEV, overrides=dict(opponent='self', **overrides))
    place(env)
    env._sample_link()
    env._update_sensors(env._pos_si())
    obs = env._obs()
    lead = torch.arange(env.num_envs, device=env.device) * env.A
    o = obs[lead]
    got = dict(
        wing_shown=o[:, WING_SHOWN].mean().item(),
        wing_block_nonzero=(o[:, WING] != 0).any(dim=1).float().mean().item(),
        link_flag=o[:, WING_LINK].mean().item(),
        inside=o[:, list(INSIDE)].mean().item(),
        red_radar_has_lead=env.lock[lead + 2, 0].float().mean().item(),
        own_lock=env.lock[lead].float().mean().item(),
        track=env.track[lead].float().mean().item(),
    )
    ok = all(abs(got[k] - v) < 1e-6 for k, v in expect.items())
    shown = ', '.join(f'{k} {got[k]:.3f}' for k in got)
    want = ', '.join(f'{k} {v:g}' for k, v in expect.items())
    return ok, f'  {name}: {shown}\n      expected {want}: {"ok" if ok else "WRONG"}'


def main():
    cases = [
        ('default (ally_info, ally_state, rwr off, link_loss 0)', {},
         dict(wing_shown=1, link_flag=1, inside=0, red_radar_has_lead=1, own_lock=0, track=1)),
        ('rwr on', dict(rwr=True), dict(inside=1, red_radar_has_lead=1)),
        ('link_loss 1 (Exp 1)', dict(link_loss=1.0), dict(wing_shown=1, link_flag=0, own_lock=0, track=0)),
        ('ally_info off', dict(ally_info=False), dict(wing_shown=1, link_flag=0, own_lock=0, track=0)),
        ('ally_state off', dict(ally_state=False), dict(wing_shown=0, wing_block_nonzero=0, track=1)),
    ]
    lines = [f'check_obs_switches: {N} fights, lead = row 0 of each fight']
    ok = True
    for name, ov, expect in cases:
        good, line = run(name, ov, expect)
        ok &= good
        lines.append(line)
    lines.append('RESULT: ' + ('PASS' if ok else 'FAIL'))
    text = '\n'.join(lines)
    print(text)
    open(os.path.join(HERE, '..', 'results', 'check_obs_switches.txt'), 'w').write(text + '\n')


if __name__ == '__main__':
    main()
