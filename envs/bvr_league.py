"""
League opponent for BVREnv (2026-12-10, renders/lag_transfer/overnight_1210/WORKLOG.md section 17): blue in each fight
is drawn from a pool instead of being one fixed pilot, so training does not cycle (rock-paper-scissors) or overfit one
opponent.

    blue = the behaviour tree (envs/bvr_bt.py, its own random pilot)   with probability league_p_bt
         = a frozen policy checkpoint from the pool                    otherwise

The pool starts with league_members (exp/episode checkpoints) and grows with the learner's own checkpoints: the runner
calls add() after every save (runner/F16sim_runner.py), so the learner meets its own past selves (fictitious self-play).
At most league_max_self of those are kept (the oldest is dropped).

Which pool member: prioritized fictitious self-play (PFSP, AlphaStar): weight (1 - s)^p + floor, s = red's recent score
against that member (win 1, both lost 0.5, loss or draw 0), so members red still loses to are met more often and ones it
always beats rarely, but never never.
A draw scores 0 (a fight not won): trained policies draw 99% of their fights against each other (WORKLOG section 16),
so with draw = 0.5 PFSP could not tell the members red cannot kill from the ones it beats.

Frozen members act on blue's clean observation (no observation noise) and sample their actions (league_deterministic:
false, default) so the same checkpoint does not fly the same fight twice. Draws come from env.gen only while the league
is on, so every other config keeps its random stream.
"""
import glob
import os

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def checkpoint_path(spec):
    """'exp/episode' -> the actor of the newest run of that experiment; a path to a .pt file is kept as it is."""
    if spec.endswith('.pt'):
        return spec
    exp, ep = spec.split('/')
    runs = sorted(glob.glob(f'{ROOT}/scripts/runs/*_BVR_*_ppo_{exp}'))
    assert runs, f'no run for {exp}'
    return f'{runs[-1]}/episode_{ep}/actor_latest.pt'


class BVRLeague:
    def __init__(self, env):
        cfg, dev = env.config, env.device
        self.env = env
        self.p_bt = float(getattr(cfg, 'league_p_bt', 0.3))
        self.max_self = int(getattr(cfg, 'league_max_self', 10))
        self.pfsp_power = float(getattr(cfg, 'league_pfsp_power', 2.0))
        self.pfsp_floor = float(getattr(cfg, 'league_pfsp_floor', 0.05))
        self.deterministic = bool(getattr(cfg, 'league_deterministic', False))
        self.members = []                          # dicts: name, path, actor, score (red's recent score vs it), games, fixed
        for spec in getattr(cfg, 'league_members', []):
            self.add(checkpoint_path(spec), name=spec, fixed=True)
        E = env.num_envs
        self.pilot = torch.full((E,), -1, dtype=torch.long, device=dev)   # -1 = behaviour tree, else pool index
        self.rnn = torch.zeros((E, 1, 128), device=dev)                   # frozen members' recurrent state (blue)
        self.stepped = torch.zeros(E, dtype=torch.bool, device=dev)       # the fight has run since its pilot was drawn
        self.stats = {}

    # ------------------------------------------------------------------ pool
    def add(self, path, name=None, fixed=False):
        from algorithms.ppo.ppo_actor import PPOActor
        from envs.bvr_env import _ControlPolicyArgs
        env = self.env
        actor = PPOActor(_ControlPolicyArgs(), env.observation_space, env.action_space, device=torch.device(env.device))
        actor.load_state_dict(torch.load(path, map_location=env.device))
        actor.eval()
        if name is None:                           # .../runs/<date>_BVR_..._<exp>/episode_<k>/actor_latest.pt -> self/<k>
            name = 'self/' + os.path.basename(os.path.dirname(path)).replace('episode_', '')
        self.members.append(dict(name=name, path=path, actor=actor, score=0.5, games=0, fixed=fixed))
        selfs = [i for i, m in enumerate(self.members) if not m['fixed']]
        if len(selfs) > self.max_self:            # drop the oldest own snapshot; fights still flown by it go to the tree
            gone = selfs[0]
            self.members.pop(gone)
            self.pilot[self.pilot == gone] = -1
            self.pilot[self.pilot > gone] -= 1
        print(f'league: + {name} ({path}); pool {[m["name"] for m in self.members]}', flush=True)

    def weights(self):
        s = torch.tensor([m['score'] for m in self.members])
        return (1.0 - s).clamp(min=0.0) ** self.pfsp_power + self.pfsp_floor

    # ------------------------------------------------------------------ fights
    def reset(self, env_mask):
        """Called by BVREnv._reset before new fights start: score the fights that just ended, then draw blue pilots."""
        env = self.env
        oc = env.outcome
        ended = env_mask & (oc > 0) & self.stepped     # (env.reset() right after a step must not score twice)
        if ended.any():
            score = torch.where(oc == 1, 1.0, torch.where(oc == 3, 0.5, 0.0))   # draw (4) counts as not won
            p = self.pilot
            bt = ended & (p < 0)
            self._count('fights vs tree', bt.sum())
            self._count('red wins vs tree', (bt & (oc == 1)).sum())
            pool = ended & (p >= 0)
            self._count('fights vs pool', pool.sum())
            self._count('red wins vs pool', (pool & (oc == 1)).sum())
            self._count('red lost vs pool', (pool & ((oc == 2) | (oc == 3))).sum())
            if pool.any() and self.members:
                k = torch.bincount(p[pool], minlength=len(self.members)).cpu()
                tot = torch.bincount(p[pool], weights=score[pool], minlength=len(self.members)).cpu()
                for i, m in enumerate(self.members):
                    if k[i]:
                        a = min(1.0, float(k[i]) / 500.0)        # moving average over about the last 500 fights
                        m['score'] += a * (float(tot[i]) / float(k[i]) - m['score'])
                        m['games'] += int(k[i])
        E = int(env_mask.sum())
        if E == 0:
            return
        idx = env_mask.nonzero().squeeze(-1)
        use_bt = torch.rand(E, generator=env.gen).to(env.device) < self.p_bt
        if self.members:
            pick = torch.multinomial(self.weights(), E, replacement=True, generator=env.gen).to(env.device)
            self.pilot[idx] = torch.where(use_bt, -1, pick)
        else:
            self.pilot[idx] = -1
        self.rnn[idx] = 0.0
        self.stepped[idx] = False

    @torch.no_grad()
    def act(self, obs, bt_action):
        """Blue's actions: the tree's where blue is the tree, the frozen member's elsewhere. Red rows are left as given."""
        action = bt_action
        self.stepped[:] = True
        for i, m in enumerate(self.members):
            fights = (self.pilot == i).nonzero().squeeze(-1)
            if len(fights) == 0:
                continue
            rows = 2 * fights + 1
            a, _, h = m['actor'](obs[rows], self.rnn[fights], torch.ones((len(rows), 1), device=obs.device),
                                 deterministic=self.deterministic)
            self.rnn[fights] = h
            action[rows] = a.long()
        return action

    def _count(self, key, value):
        self.stats[key] = self.stats.get(key, 0) + float(value)

    def pop_stats(self):
        s, self.stats = self.stats, {}
        out = {}
        if s.get('fights vs tree'):
            out['league/red wins vs tree'] = s['red wins vs tree'] / s['fights vs tree']
        if s.get('fights vs pool'):
            out['league/red wins vs pool'] = s['red wins vs pool'] / s['fights vs pool']
            out['league/red lost vs pool'] = s['red lost vs pool'] / s['fights vs pool']
        for m in self.members:
            out[f'league/score vs {m["name"]}'] = m['score']
        out['league/pool size'] = len(self.members)
        return out
