"""
Checks of the 2-ship behaviour-tree opponent (envs/bvr_team_bt.py), no training. 2026-12-17.

  1 interface      actions (n, 5) in range for red rows; blue rows taken from the learner; 65-dim obs; finite
  2 inputs only    the tree's red actions depend only on red's observation rows: scrambling the blue rows (and
                   everything blue knows) leaves them unchanged; the same obs gives the same actions
  3 red info fixed red's tracks and link flags do not change with blue's condition (enemy_info full / link_loss 1)
  4 starts         the first fights start the same with opponent rule and bt (the tree draws from its own generator)
  5 sort           while both red and both blue aircraft are alive, the two red aircraft hold different targets
  6 partial reset  ending one fight redraws only that fight's pilots and sort
  7 baselines      fights against the tree with blue = random actions, blue = the smoke-test rule, blue = the same
                   tree (mirror: blue and red should win about equally); leaf use of red

python renders/bvr_team/scripts/check_team_bt.py [fights=512] [decisions=600] [device=cuda:0]
"""
import os
import sys
import time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'envs'))
from bvr_team_env import BVRTeamEnv  # noqa: E402
from bvr_team_bt import TeamBehaviorTree, NODES, TeamObsIndex  # noqa: E402

opts = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
N, STEPS, DEV = int(opts.get('fights', 512)), int(opts.get('decisions', 600)), opts.get('device', 'cuda:0')
BT = dict(opponent='scripted', scripted_pilot='bt')
out_lines = []


def say(s=''):
    print(s, flush=True)
    out_lines.append(s)


def random_actions(env, g):
    nv = env.action_space.nvec
    return torch.stack([torch.randint(0, int(v), (len(env.learner),), generator=g) for v in nv], -1).to(env.device)


def check_interface():
    env = BVRTeamEnv(8, 'bvr_team', random_seed=5, device=DEV, overrides=BT)
    obs = env.reset()
    red = env.team == 1
    g = torch.Generator().manual_seed(0)
    ok = obs.shape == (16, 65)
    for _ in range(40):
        a = random_actions(env, g)
        obs, rew, done, *_ = env.step(a)
        act = env.action
        nv = torch.tensor(env.action_space.nvec, device=DEV)
        ok &= bool(((act[red] >= 0) & (act[red] < nv)).all())
        ok &= bool((act[env.learner] == a).all())
        ok &= bool(torch.isfinite(obs).all() & torch.isfinite(rew).all())
    say(f'1 interface: obs {tuple(obs.shape)}, red actions in range, blue rows = learner actions, finite: {"ok" if ok else "FAIL"}')
    return ok


def check_inputs_only():
    env = BVRTeamEnv(64, 'bvr_team', random_seed=6, device=DEV, overrides=BT)
    env.reset()
    g = torch.Generator().manual_seed(1)
    red = env.team == 1
    worst, same = 0, True
    for _ in range(60):
        env.step(random_actions(env, g))
        obs = env._obs()
        state = {k: v.clone() for k, v in vars(env.bt).items() if torch.is_tensor(v)}
        a1 = env.bt.act(obs)
        tick = {k: v.clone() for k, v in vars(env.bt).items() if torch.is_tensor(v)}
        for k, v in state.items():                    # every comparison starts from the same snapshot
            setattr(env.bt, k, v.clone())
        scrambled = obs.clone()
        scrambled[~red] = torch.randn_like(scrambled[~red]) * 5
        a2 = env.bt.act(scrambled)
        for k, v in state.items():
            setattr(env.bt, k, v.clone())
        for k, v in state.items():
            setattr(env.bt, k, v.clone())
        a3 = env.bt.act(obs)
        after = {k: v.clone() for k, v in vars(env.bt).items() if torch.is_tensor(v)}
        same &= all(bool((after[k] == v).all()) for k, v in tick.items())   # one tick from the snapshot, either way
        for k, v in tick.items():                     # leave the tree as one real tick on obs left it
            setattr(env.bt, k, v.clone())
        worst = max(worst, int((a1[red] != a2[red]).any(1).sum()))
        same &= bool((a1 == a3).all())
    ok = worst == 0 and same
    say(f'2 inputs only: red decisions changed by scrambling blue rows: {worst}; same obs and snapshot -> same actions '
        f'and tree state: {same}: {"ok" if ok else "FAIL"}')
    return ok


def check_red_info_fixed():
    res = {}
    for name, ovr in (('Exp 2 (tracks, link 0)', {}), ('Exp 0 (blue full)', dict(enemy_info='full')),
                      ('Exp 1 (blue link_loss 1)', dict(link_loss=1.0))):
        env = BVRTeamEnv(128, 'bvr_team', random_seed=7, device=DEV, overrides={**BT, **ovr})
        env.reset()
        g = torch.Generator().manual_seed(2)
        red, blue = env.team == 1, env.team == 0
        link_red, link_blue, age_red, age_blue = [], [], [], []
        for _ in range(60):
            env.step(random_actions(env, g))
            live = env.alive & env.alive[env.mates[:, 0]]
            link_red.append(env.link[red & live].float().mean().item())
            link_blue.append(env.link[blue & live].float().mean().item())
            age_red.append((env.est_age[red] > 0).float().mean().item())
            age_blue.append((env.est_age[blue] > 0).float().mean().item())
        m = lambda x: sum(x) / len(x)
        res[name] = (m(link_red), m(link_blue), m(age_red), m(age_blue))
        say(f'3 {name:26s}: red link up {res[name][0]:.3f}, blue link up {res[name][1]:.3f}; '
            f'share of estimates not current: red {res[name][2]:.3f}, blue {res[name][3]:.3f}')
    ok = all(abs(v[0] - 1.0) < 1e-9 and v[2] > 0 for v in res.values())
    ok &= res['Exp 0 (blue full)'][3] == 0 and res['Exp 1 (blue link_loss 1)'][1] == 0
    say(f'3 red info fixed (red link always up, red on tracks in every condition; blue follows its own): {"ok" if ok else "FAIL"}')
    return ok


def check_starts():
    a = BVRTeamEnv(64, 'bvr_team', random_seed=8, device=DEV, overrides=dict(opponent='scripted', scripted_pilot='rule'))
    b = BVRTeamEnv(64, 'bvr_team', random_seed=8, device=DEV, overrides=BT)
    a.reset(), b.reset()
    d = (a.model.s - b.model.s).abs().max().item()
    say(f'4 starts: largest state difference of the first fights, rule vs bt: {d:.3g}: {"ok" if d == 0 else "FAIL"}')
    return d == 0


def check_sort():
    env = BVRTeamEnv(256, 'bvr_team', random_seed=9, device=DEV, overrides=BT)
    env.reset()
    g = torch.Generator().manual_seed(3)
    A, k = env.A, env.k
    split = tot = 0
    kinds = torch.zeros(2)
    for _ in range(120):
        env.step(random_actions(env, g))
        al = env.has_prev.view(-1, A)                 # alive when the decision was made (False once a fight restarted)
        full = al.all(1)
        t = env.action[:, 4].view(-1, A)[:, k:]       # the targets red flew this decision
        split += int((full & (t[:, 0] != t[:, 1])).sum())
        tot += int(full.sum())
        kinds += torch.bincount(env.bt.sort_kind.view(-1, A)[full, k], minlength=2).cpu().float()
    ok = tot > 0 and split == tot
    say(f'5 sort: red targets differ in {split}/{tot} fight-decisions with all four alive; lead sort azimuth '
        f'{kinds[0] / kinds.sum():.2f}, range {kinds[1] / kinds.sum():.2f}: {"ok" if ok else "FAIL"}')
    return ok


def check_partial_reset():
    env = BVRTeamEnv(4, 'bvr_team', random_seed=10, device=DEV, overrides=BT)
    env.reset()
    g = torch.Generator().manual_seed(4)
    for _ in range(3):
        env.step(random_actions(env, g))
    before = {k: v.clone() for k, v in vars(env.bt).items() if torch.is_tensor(v) and v.shape[:1] == (env.n,)}
    mask = torch.tensor([False, True, False, False], device=DEV)
    env._reset(mask)
    rows = mask.repeat_interleave(env.A)
    red = env.team == 1
    kept = all(bool((v[~rows] == before[k][~rows]).all()) for k, v in vars(env.bt).items() if k in before)
    redrawn = bool((env.bt.launch_m[rows & red] != before['launch_m'][rows & red]).all()) and not bool(env.bt.sorted[rows].any())
    # current state (node) is cleared for the new fight; the record of the last decision (last_node) is not
    split = bool((env.bt.node[rows] == -1).all()) and bool((env.bt.last_node[rows] == before['last_node'][rows]).all()) \
        and bool((before['last_node'][rows & red] >= 0).any())
    ok = kept and redrawn and split
    say(f'6 partial reset: other fights\' tree state kept {kept}; reset fight redrawn {redrawn}; '
        f'node cleared and last_node kept {split}: {"ok" if ok else "FAIL"}')
    return ok


def baseline(blue):
    env = BVRTeamEnv(N, 'bvr_team', random_seed=11, device=DEV, overrides=BT)
    env.reset()
    g = torch.Generator().manual_seed(5)
    mirror = TeamBehaviorTree(env, seed=999, team=0) if blue == 'tree' else None
    if mirror is not None:
        mirror.reset(torch.ones(N, dtype=torch.bool, device=DEV))
    leaves = torch.zeros(len(NODES))
    mismatch = decisions = 0
    say(f'7 blue = {blue}: run info {env.run_info()}' + (f', mirror tree seed {mirror.seed}' if mirror is not None else ''))
    t0 = time.time()
    for _ in range(STEPS):
        if blue == 'random':
            a = random_actions(env, g)
        elif blue == 'rule':
            bt, env.bt = env.bt, None
            a = env.scripted_action()[env.learner]
            env.bt = bt
        else:
            a = mirror.act(env._obs())[env.learner]
        live = (env.team == 1) & env.alive                  # red aircraft flying when the decision is made
        env.step(a)
        if mirror is not None:
            mirror.reset(env.outcome > 0)
        rec = env.bt.last_node                              # the record of that decision (survives the reset)
        mismatch += int(((rec >= 0) != live).sum())
        decisions += int(live.sum())
        leaves += torch.bincount(rec[live], minlength=len(NODES)).cpu().float()
    say(f'    red decisions by live aircraft: {decisions}; rows where "decided" and "alive before" disagree: {mismatch}'
        f' ({"ok" if mismatch == 0 else "FAIL"})')
    s = env.pop_stats()
    if not s:
        say(f'7 blue = {blue:6s}: no fight ended in {STEPS} decisions')
        return s, None
    f = s['bvr/fights']
    say(f'7 blue = {blue:6s}: {int(f)} fights; blue won {s["bvr/blue won"]:.3f}, red won {s["bvr/red won"]:.3f}, '
        f'both lost {s["bvr/both lost"]:.3f}, draws {s["bvr/draw, time ran out"] + s["bvr/draw, missiles spent"]:.3f}; '
        f'fight {s["bvr/fight length (s)"]:.0f} s; launches/aircraft {s["bvr/launches per aircraft"]:.2f}; '
        f'hits/launch {s["bvr/hits per launch"]:.3f}; launch km {s["bvr/launch range (km)"]:.1f}; '
        f'lost to limits {s["bvr/flew out of limits"]:.3f}  ({time.time() - t0:.0f} s)')
    share = leaves / leaves.sum()
    say('    red leaves: ' + ', '.join(f'{n} {v:.3f}' for n, v in zip(NODES, share.tolist()) if v > 0))
    return s, share


def main():
    say(f'check_team_bt: device {DEV}')
    ok = all([check_interface(), check_inputs_only(), check_red_info_fixed(), check_starts(), check_sort(),
              check_partial_reset()])
    say(f'RESULT (1-6): {"PASS" if ok else "FAIL"}')
    for blue in ('random', 'rule', 'tree'):
        baseline(blue)
    path = os.path.join(HERE, '..', 'results', 'check_team_bt.txt')
    with open(path, 'w') as fh:
        fh.write('\n'.join(out_lines) + '\n')


if __name__ == '__main__':
    main()
