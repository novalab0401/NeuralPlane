"""
Week 1, step 4 of the 2v2 plan (Notion "편대 BVR 공중전 연구 계획", 5.2): does a wingman's radar track reach me over the
datalink, as often as the link is up?

Geometry, set by hand in every fight: our (blue) lead flies north; its wingman 5 km east of it flies east; the red
(enemy) flight is 50 km east of the lead. So both red aircraft are 90 deg off the lead's nose (outside its +-60 deg radar) and dead
ahead of the wingman (inside its radar). For link_loss 0, 0.5 and 1, the link is drawn anew at every decision; the lead
should hold a shared track of each red aircraft exactly when the link from its wingman is up, and its own radar
never.

    python renders/bvr_team/scripts/check_link.py [fights=512] [draws=200] [device=cuda:0]
"""
import math
import os
import sys
import torch

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'envs'))
from bvr_team_env import BVRTeamEnv, FT  # noqa: E402

opts = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
N, DRAWS, DEV = int(opts.get('fights', 512)), int(opts.get('draws', 200)), opts.get('device', 'cuda:0')


def place(env):
    """Put every fight into the test geometry (ft, rad): rows lead, wing (blue), red1, red2."""
    m = env.model
    s = torch.zeros((env.n, m.num_states), device=env.device)
    km = 1000.0 / FT
    xy = torch.tensor([[0, 0], [0, 5], [-2, 50], [2, 50]], device=env.device, dtype=torch.float32) * km  # (north, east)
    hd = torch.tensor([0.0, math.pi / 2, -math.pi / 2, -math.pi / 2], device=env.device)
    s[:, 0:2] = xy.repeat(env.num_envs, 1)
    s[:, 2] = 25000.0
    s[:, 5] = hd.repeat(env.num_envs)
    s[:, 6] = 700.0
    u = torch.zeros((env.n, m.num_controls), device=env.device)
    u[:, 0] = 2000.0
    m.set_state(torch.ones(env.n, dtype=torch.bool, device=env.device), s, u)
    env._update_sensors(env._pos_si())


def main():
    lines = [f'check_link: {N} fights, {DRAWS} link draws each; lead = row 0 of each fight, wingman = row 1']
    ok = True
    for loss in (0.0, 0.5, 1.0):
        env = BVRTeamEnv(N, 'bvr_team', random_seed=5, device=DEV, overrides=dict(link_loss=loss, opponent='self'))
        place(env)
        lead = torch.arange(env.num_envs, device=env.device) * env.A
        wing = lead + 1
        own = shared = up = 0.0
        exact = True
        for _ in range(DRAWS):
            env._sample_link()
            env._update_sensors(env._pos_si())
            link_up = env.link[lead, 0]                                     # the link from the wingman to the lead
            own += env.lock[lead].float().mean().item()
            shared += env.track[lead].float().mean().item()
            up += link_up.float().mean().item()
            # the lead's track of each red = the wingman's lock of it, while the link is up
            exact &= bool(torch.equal(env.track[lead], env.lock[wing] & link_up[:, None]))
        own, shared, up = own / DRAWS, shared / DRAWS, up / DRAWS
        wing_lock = env.lock[wing].float().mean().item()
        lines.append(f'  link_loss {loss:.1f}: link up {up:.3f} of draws; lead own radar on red {own:.3f}; '
                     f'wingman radar on red {wing_lock:.3f}; lead track of red (shared) {shared:.3f}; '
                     f'track == wingman lock AND link: {exact}')
        ok &= exact and own == 0.0 and wing_lock == 1.0 and abs(shared - (1 - loss)) < 0.02
    lines.append('RESULT: ' + ('PASS' if ok else 'FAIL'))
    text = '\n'.join(lines)
    print(text)
    open(os.path.join(HERE, '..', 'results', 'check_link.txt'), 'w').write(text + '\n')


if __name__ == '__main__':
    main()
