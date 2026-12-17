"""
BVRTeamEnv: k-vs-k beyond-visual-range combat (2v2 with team_size 2), branch dev_2v2, 2026-12-16.

The research plan is the Notion page "편대 BVR 공중전 연구 계획" (4380031a6593809fa4d0d6fc18b22af0); the base config is
configs/bvr_team.yaml. Everything about flying and missiles is BVREnv's (envs/bvr_env.py), generalised from "my one
enemy" to "the enemy I chose among k": with team_size 1 and the same config this env flies bit-for-bit what BVREnv
flies (renders/bvr_team/scripts/check_1v1_equivalence.py).

What is new:
- teams of k aircraft; a fight ends when one flight is gone (and no missile still flies), when every surviving aircraft
  has no missile left, or at max_time;
- a fifth action, the target (which enemy the heading offset is measured from and a launch goes to);
- radar tracks per (aircraft, enemy) and a datalink inside the flight (link_loss per decision and direction);
- missile support by any linked flight member that tracks the target (missile_support: team), so a shooter can turn
  away while its wingman keeps the target in radar (Ostrom et al. 2023; Zhang et al. 2024);
- enemy_info: full (exact enemy states, as every 1v1 config) or tracks (only what my or my wingman's radar sees; else
  the last sighting dead-reckoned and its age). The 1v1 radar configs restricted launch and guidance but always put the
  exact enemy state in the observation; tracks closes that gap.
- 2026-12-17 (research plan 3.2, Exp 0-3): ally_state (the wingman's own state in my observation, a controlled
  assumption, on in every condition) is apart from ally_info (enemy tracks and missile support over the datalink, the
  variable that link_loss degrades); rwr: false hides "I am inside its radar cone" (the plan has no RWR yet).

Rows: fight f has aircraft rows f*2k .. f*2k+2k-1, our flight first (lead, wingman, ...), then the enemy's.
Colours (from 2026-12-17, as in real exercises): our flight, the learner, is BLUE; the enemy flight is RED.
"""
import math
import os
import sys
import gym
import numpy as np
import torch
sys.path.append(os.path.dirname(os.path.realpath(__file__)))
from models.F16.F16_fcs import F16FlightControl
from models.missile_model import MissileModel, AIM120C
from utils.utils import parse_config, wrap_PI
from bvr_env import ned_velocity, FT, MACH


class BVRTeamEnv(gym.Env):

    def __init__(self, num_envs=1, config='bvr_team', random_seed=None, device="cuda:0", overrides=None):
        super().__init__()
        self.config = cfg = parse_config(config)
        for key, value in (overrides or {}).items():
            setattr(cfg, key, value)
        self.device = dev = torch.device(device)
        self.num_envs = num_envs
        self.k = k = int(getattr(cfg, 'team_size', 2))
        self.A = A = 2 * k                                  # aircraft per fight
        self.n = n = A * num_envs
        if random_seed is not None:
            torch.manual_seed(random_seed)
            torch.cuda.manual_seed_all(random_seed)
            np.random.seed(random_seed)
        # starting conditions from their own CPU generator (as BVREnv), datalink drops from another one, so a seed
        # gives the same fights on any device and whatever the link does
        # self.seeds records the seed each generator really started from (drawn ones too), for run logs
        self.gen, self.link_gen = torch.Generator(), torch.Generator()
        if random_seed is not None:
            self.gen.manual_seed(random_seed)
            self.link_gen.manual_seed(random_seed + 7919)
        else:
            self.gen.seed()
            self.link_gen.seed()
        self.seeds = {'random_seed': random_seed, 'start': self.gen.initial_seed(), 'link': self.link_gen.initial_seed(),
                      'torch_global': torch.initial_seed()}

        assert getattr(cfg, 'controller', 'fcs') == 'fcs', 'BVRTeamEnv flies with the classical flight controller only'
        assert getattr(cfg, 'action_mode', 'discrete') == 'discrete', 'BVRTeamEnv has discrete options only'
        assert not getattr(cfg, 'reward_switch', 0.0) and not getattr(cfg, 'obs_prev_choice', False)
        model = getattr(cfg, 'aircraft_model', 'lag_f16')
        if model == 'lag_f16':
            from models.lag_f16 import LAGF16Model
            self.model = LAGF16Model(cfg, n, dev)
        elif model == 'jsbsim':
            from models.jsbsim_f16_model import JSBSimF16Model
            self.model = JSBSimF16Model(cfg, n, dev)
        else:
            from models.F16_model import F16Model
            self.model = F16Model(cfg, n, dev, None)
        self.dt = self.model.dt
        self.ctrl_steps = round(getattr(cfg, 'control_interval', 0.2) / self.dt)
        self.fcs = F16FlightControl(n, dev, self.dt, getattr(cfg, 'fcs_params', None))

        # ---- who is who
        rows = torch.arange(n, device=dev)
        self.fight = rows // A
        j = rows % A
        self.team = j // k                                                   # 0 blue (ours), 1 red (enemy)
        base = self.fight * A
        ar = torch.arange(k, device=dev)
        self.enemies = base[:, None] + (1 - self.team)[:, None] * k + ar     # (n, k) rows of my enemies
        if k > 1:
            table = torch.stack([torch.cat((ar[:s], ar[s + 1:])) for s in range(k)])   # (k, k-1) the other slots
            self.mates = base[:, None] + self.team[:, None] * k + table[j % k]          # (n, k-1) my wingmen
        else:
            self.mates = torch.zeros((n, 0), dtype=torch.long, device=dev)
        self.ammo = torch.tensor(cfg.missiles, device=dev)[self.team]
        self.M = M = max(max(cfg.missiles), 1)
        self.missiles = MissileModel(n * M, dev, self.dt, {**AIM120C, **getattr(cfg, 'missile_params', {})})
        self.slot_owner = torch.arange(n * M, device=dev) // M
        self.own_slots = rows[:, None] * M + torch.arange(M, device=dev)      # (n, M)
        self.enemy_slots = self.own_slots[self.enemies].reshape(n, k * M)    # (n, kM) every slot of my enemies
        self.slot_tidx = torch.zeros(n * M, dtype=torch.long, device=dev)    # which of its owner's enemies a slot flies at

        self.opponent = cfg.opponent
        self.random_seed = random_seed
        self.learner = rows if self.opponent == 'self' else rows[self.team == 0]
        self.num_agents = len(self.learner) // num_envs

        rad = lambda x: torch.deg2rad(torch.tensor(x, dtype=torch.float32, device=dev))
        self.heading_offsets = rad(cfg.heading_offsets_deg)
        self.climb_angles = rad(cfg.climb_angles_deg)
        self.speeds = torch.tensor(cfg.speeds_fps, dtype=torch.float32, device=dev)
        self.action_space = gym.spaces.MultiDiscrete([len(self.heading_offsets), len(self.climb_angles), len(self.speeds), 2, k])
        self.num_actions = 5

        # ---- sensors and datalink
        self.radar = cfg.radar
        self.lock_range = cfg.radar_range_km * 1000.0 if self.radar else float('inf')
        self.lock_cos = math.cos(math.radians(cfg.radar_gimbal_deg if self.radar else cfg.max_launch_angle_deg))
        self.seeker_range = cfg.seeker_range_km * 1000.0
        self.acquire_cos = math.cos(math.radians(cfg.seeker_acquire_deg))
        self.gimbal_cos = math.cos(math.radians(cfg.seeker_gimbal_deg))
        self.warn_active_only = cfg.missile_warning == 'active'
        # enemy_info, ally_info, link_loss: the blue flight's information condition (the variable of Exp 0-3);
        # red_enemy_info, red_ally_info, red_link_loss: the red flight's, fixed across them (default: as blue's)
        self.enemy_info = getattr(cfg, 'enemy_info', 'full')
        self.ally_info = bool(getattr(cfg, 'ally_info', True)) and k > 1      # tracks and support over the link
        self.link_loss = float(getattr(cfg, 'link_loss', 0.0))
        self.red_enemy_info = getattr(cfg, 'red_enemy_info', self.enemy_info)
        self.red_ally_info = bool(getattr(cfg, 'red_ally_info', self.ally_info)) and k > 1
        self.red_link_loss = float(getattr(cfg, 'red_link_loss', self.link_loss))
        for info in (self.enemy_info, self.red_enemy_info):
            assert info in ('full', 'tracks')
            assert self.radar or info == 'full', 'enemy_info: tracks needs radar: true'
        blue = self.team == 0
        per_team = lambda b_val, r_val, dtype: torch.where(blue, torch.tensor(b_val, dtype=dtype, device=dev),
                                                           torch.tensor(r_val, dtype=dtype, device=dev))
        self.tracks_row = per_team(self.enemy_info == 'tracks', self.red_enemy_info == 'tracks', torch.bool)
        self.ally_info_row = per_team(self.ally_info, self.red_ally_info, torch.bool)
        self.link_loss_row = per_team(self.link_loss, self.red_link_loss, torch.float32)
        self.ally_state = bool(getattr(cfg, 'ally_state', True)) and k > 1    # the wingman's state in my observation
        self.rwr = bool(getattr(cfg, 'rwr', False))                           # "its radar has me" in my observation
        self.team_support = getattr(cfg, 'missile_support', 'team') == 'team'
        self.launch_on_team = getattr(cfg, 'launch_on', 'own') == 'team'

        z = lambda *shape, dtype=torch.float32: torch.zeros(shape, dtype=dtype, device=dev)
        self.alive = z(n, dtype=torch.bool)
        self.cause = z(n, dtype=torch.long)            # 0 not lost, 1 shot down, 2 flight limits
        self.t = z(num_envs)
        self.used = z(n, dtype=torch.long)
        self.last_launch = z(n)
        self.lock = z(n, k, dtype=torch.bool)          # my own radar has enemy j (range and scan cone; without radar: launch cone)
        self.track = z(n, k, dtype=torch.bool)         # my own or a linked wingman's radar has enemy j
        self.link = torch.ones((n, max(k - 1, 0)), dtype=torch.bool, device=dev)   # the link from wingman m to me is up
        self.est_pos, self.est_vel, self.est_age = z(n, k, 3), z(n, k, 3), z(n, k)  # what I know of each enemy, and since when
        self.target_heading, self.target_vt, self.climb_cmd = z(n), z(n), z(n)
        self.belief_pos, self.belief_vel = z(n * M, 3), z(n * M, 3)   # where each missile thinks its target is
        self.seeker = z(n * M, dtype=torch.bool)
        self.guided = z(n * M, dtype=torch.bool)       # supported now (own seeker, or a linked track of its target)
        self.launch_range = z(num_envs)
        self.tally = z(num_envs, 3)                    # per fight: launches, hits, sum of launch ranges (km)
        self._rew = z(n)
        self.action = z(n, 5, dtype=torch.long)
        self.has_prev = z(n, dtype=torch.bool)
        self.outcome = z(num_envs, dtype=torch.long)   # 0 going, 1 blue (ours) won, 2 red won, 3 both lost, 4 draw
        self.stats = {}
        self.record = False
        self.trace = []
        self._noise_idx = None
        # scripted_pilot (opponent: scripted): rule = scripted_action's smoke-test rule; bt = the 2-ship behaviour tree
        # (envs/bvr_team_bt.py), a new pilot per red aircraft per fight, from its own generator
        self.scripted_pilot = getattr(cfg, 'scripted_pilot', 'rule')
        assert self.scripted_pilot in ('rule', 'bt')
        self.bt = None
        if self.opponent != 'self' and self.scripted_pilot == 'bt':
            try:
                from .bvr_team_bt import TeamBehaviorTree
            except ImportError:
                from bvr_team_bt import TeamBehaviorTree
            self.bt = TeamBehaviorTree(self, None if random_seed is None else random_seed + 104729)
            self.seeds['bt'] = self.bt.seed
        self._reset(torch.ones(num_envs, dtype=torch.bool, device=dev))
        self.num_observation = self._obs().shape[1]
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.num_observation,))

    # ------------------------------------------------------------------ helpers
    def _pos_si(self):
        return self.model.s[:, :3] * FT

    def _vel_si(self):
        return ned_velocity(self.model.s) * FT

    def _uniform(self, bounds, size):
        return bounds[0] + (bounds[1] - bounds[0]) * torch.rand(size, generator=self.gen).to(self.device)

    def _t_rows(self):
        return self.t[self.fight]

    def _count(self, key, value):
        self.stats[key] = self.stats.get(key, 0) + float(value)

    def _estimate(self):
        """Where I believe each enemy is now: the last sighting moved on by its velocity for its age (exact when seen)."""
        return self.est_pos + self.est_vel * self.est_age[..., None]

    def _update_sensors(self, pos, elapsed=0.0):
        """Own radar tracks, the flight's shared tracks, and what each aircraft knows of each enemy."""
        s, E = self.model.s, self.enemies
        nose = torch.stack((torch.cos(s[:, 4]) * torch.cos(s[:, 5]), torch.cos(s[:, 4]) * torch.sin(s[:, 5]), torch.sin(s[:, 4])), -1)
        rel = pos[E] - pos[:, None]                                          # (n, k, 3)
        dist = rel.norm(dim=-1).clamp(min=1.0)
        self.lock = (self.alive[:, None] & self.alive[E] & (dist <= self.lock_range)
                     & ((rel * nose[:, None]).sum(-1) / dist >= self.lock_cos))
        track = self.lock
        if self.k > 1:
            # a wingman's track reaches me if my flight shares tracks (ally_info) and the link from it to me is up
            # (my wingman's enemies are mine, same order)
            shared = (self.link[:, :, None] & self.lock[self.mates] & self.alive[self.mates][:, :, None]).any(dim=1)
            track = track | (shared & self.ally_info_row[:, None])
        self.track = track
        # full: the exact state of every enemy, also one that is down (it stays where it was lost, as BVREnv's heading
        # reference does); tracks: only live enemies in a track, so a lost one's last sighting just ages
        seen = torch.where(self.tracks_row[:, None], self.track & self.alive[E], torch.ones_like(self.track))
        vel = self._vel_si()
        self.est_pos = torch.where(seen[..., None], pos[E], self.est_pos)
        self.est_vel = torch.where(seen[..., None], vel[E], self.est_vel)
        self.est_age = torch.where(seen, torch.zeros_like(self.est_age), self.est_age + elapsed)

    def _can_launch(self, tidx):
        """May each aircraft launch at its enemy number tidx now?"""
        rows = torch.arange(self.n, device=self.device)
        tgt = self.enemies[rows, tidx]
        held = (self.track if self.launch_on_team else self.lock)[rows, tidx]
        return (self.alive & self.alive[tgt] & held & (self.used < self.ammo)
                & (self._t_rows() - self.last_launch >= self.config.min_launch_interval))

    def _sample_link(self):
        lossy = self.ally_info_row & (self.link_loss_row > 0)
        if lossy.any():
            up = torch.rand(self.link.shape, generator=self.link_gen).to(self.device) >= self.link_loss_row[:, None]
            self.link = up | ~lossy[:, None]

    # ------------------------------------------------------------------ reset
    def _reset(self, env_mask):
        cfg, m, k, A = self.config, self.model, self.k, self.A
        E = int(env_mask.sum())
        if E == 0:
            return
        rows = env_mask.repeat_interleave(A)
        # draws in BVREnv's order, so team_size 1 starts the same fights; formation draws come after them
        bearing = self._uniform((-math.pi, math.pi), E)                      # from the blue flight's centre to red's
        dist = self._uniform(cfg.init_range_km, E) * 1000.0 / FT
        err = math.radians(cfg.init_heading_error_deg)
        s = torch.zeros((A * E, m.num_states), device=self.device)
        s[:, 2] = self._uniform(cfg.init_altitude_ft, A * E)
        heading = torch.zeros(A * E, device=self.device)
        blue = torch.arange(A * E, device=self.device) % A < k                # our flight's rows
        heading[blue] = wrap_PI(bearing.repeat_interleave(k) + self._uniform((-err, err), k * E))
        heading[~blue] = wrap_PI(bearing.repeat_interleave(k) + math.pi + self._uniform((-err, err), k * E))
        s[:, 5] = heading
        s[:, 6] = self._uniform(cfg.init_vt_fps, A * E)
        north = torch.zeros(A * E, device=self.device)
        east = torch.zeros(A * E, device=self.device)
        north[~blue] = (dist * torch.cos(bearing)).repeat_interleave(k)
        east[~blue] = (dist * torch.sin(bearing)).repeat_interleave(k)
        launch_range = self._uniform(cfg.scripted_launch_range_km, E) * 1000.0
        if k > 1:
            # line abreast across the axis between the flights, centred on the flight's centre; the wingman a little
            # behind or ahead (formation_depth_km); one spacing per flight
            spacing = self._uniform(cfg.formation_spacing_km, 2 * E) * 1000.0 / FT          # (flight)
            depth = self._uniform(getattr(cfg, 'formation_depth_km', [0, 0]), A * E) * 1000.0 / FT
            slot = (torch.arange(A * E, device=self.device) % A) % k
            lateral = (slot.float() - (k - 1) / 2) * spacing.repeat_interleave(k)
            lateral = torch.where(blue, lateral, -lateral)
            depth = torch.where(slot == 0, torch.zeros_like(depth), depth)                    # the lead sets the line
            axis = bearing.repeat_interleave(A)
            back = torch.where(blue, axis + math.pi, axis)                                    # away from the enemy
            north = north + lateral * torch.cos(axis + math.pi / 2) + depth * torch.cos(back)
            east = east + lateral * torch.sin(axis + math.pi / 2) + depth * torch.sin(back)
        s[:, 0], s[:, 1] = north, east
        u = torch.zeros((A * E, m.num_controls), device=self.device)
        u[:, 0] = cfg.init_state['init_T']
        if hasattr(m, 'set_state'):
            m.set_state(rows, s, u)
        else:
            m.s[rows], m.u[rows] = s, u
            m.recent_s[rows], m.recent_u[rows] = s, u

        self.alive[rows], self.cause[rows] = True, 0
        self.t[env_mask] = 0.0
        self.used[rows], self.last_launch[rows] = 0, -1e6
        self.target_heading[rows], self.target_vt[rows], self.climb_cmd[rows] = s[:, 5], s[:, 6], 0.0
        self.has_prev[rows] = False
        self.fcs.reset(rows)
        slots = rows.repeat_interleave(self.M)
        self.missiles.reset(slots)
        self.seeker[slots] = False
        self.guided[slots] = False
        self.launch_range[env_mask] = launch_range
        self.tally[env_mask] = 0.0
        self.link[rows] = True
        # what each aircraft knows of the enemy at the start: where they are (the commit picture), age 0
        pos, vel = self._pos_si(), self._vel_si()
        self.est_pos[rows], self.est_vel[rows] = pos[self.enemies[rows]], vel[self.enemies[rows]]
        self.est_age[rows] = 0.0
        self._update_sensors(pos)
        if self.bt is not None:
            self.bt.reset(env_mask)

    def reset(self):
        self._reset(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))
        self.stats, self.trace = {}, []
        return self._noisy(self._obs())[self.learner]

    # ------------------------------------------------------------------ one decision of the BVR policy (1 s)
    @torch.no_grad()
    def step(self, action):
        """action: (num_envs * num_agents, 5) indices: heading offset, climb angle, speed, launch (0/1), target (0..k-1)."""
        action = action.long()
        if self.opponent != 'self':
            full = self.scripted_action()
            full[self.learner] = action
            action = full
        action = action.clone()
        action[:, 4] = action[:, 4].clamp(0, self.k - 1)
        self._rew = torch.zeros(self.n, device=self.device)
        self.action = action
        self.has_prev = self.alive.clone()
        self._sample_link()
        self._command(action)
        for _ in range(self.config.decision_repeat):
            self._control_decision()
        self.t += self.config.decision_repeat * self.ctrl_steps * self.dt

        # is the fight over?
        k, A = self.k, self.A
        alive = self.alive.view(-1, 2, k).any(dim=2)                         # (fights, team) any aircraft left
        flying = self.missiles.is_alive.view(self.num_envs, -1).any(dim=1)
        spent = ((self.used >= self.ammo) | ~self.alive).view(-1, A).all(dim=1)
        both, none = alive.all(dim=1), ~alive.any(dim=1)
        timeout = self.t >= self.config.max_time
        end = (~both & ~flying) | (both & spent & ~flying) | timeout
        self.outcome = end * torch.where(both, 4, torch.where(none, 3, torch.where(alive[:, 0], 1, 2)))
        rd = getattr(self.config, 'reward_draw', 0.0)
        if rd:
            self._rew[(both & timeout).repeat_interleave(A)] += rd
        if end.any():
            self._count('fights', end.sum())
            self._count('blue won', (self.outcome == 1).sum())
            self._count('red won', (self.outcome == 2).sum())
            self._count('both lost', (self.outcome == 3).sum())
            self._count('draw, time ran out', (end & both & timeout).sum())
            self._count('draw, missiles spent', (end & both & ~timeout).sum())
            lost = self.cause[end.repeat_interleave(A)]
            self._count('shot down', (lost == 1).sum())
            self._count('flew out of limits', (lost == 2).sum())
            self._count('seconds', self.t[end].sum())
            for key, value in zip(('launches', 'hits', 'launch km'), self.tally[end].sum(dim=0)):
                self._count(key, value)
        reward = self._rew
        share = getattr(self.config, 'team_reward_share', 0.0)
        if share:
            team_mean = reward.view(-1, 2, k).mean(dim=2, keepdim=True).expand(-1, 2, k).reshape(-1)
            reward = (1 - share) * reward + share * team_mean
        self._reset(end)
        done = end.repeat_interleave(A)[self.learner]
        zeros = torch.zeros_like(done)
        return self._noisy(self._obs())[self.learner], reward[self.learner], done, zeros, zeros, {}

    def run_info(self):
        """What this env plays against and from which seeds, for the run's log (opponent type, red's information
        condition, the seeds each generator really started from)."""
        info = {'opponent': self.opponent, 'scripted_pilot': self.scripted_pilot if self.opponent != 'self' else None,
                'enemy_info': self.enemy_info, 'ally_info': self.ally_info, 'link_loss': self.link_loss,
                'red_enemy_info': self.red_enemy_info, 'red_ally_info': self.red_ally_info,
                'red_link_loss': self.red_link_loss, 'seeds': dict(self.seeds)}
        if self.bt is not None:
            info['bt_sort_km'] = self.bt.sort_m / 1000.0
        return info

    def pop_stats(self):
        s, self.stats = self.stats, {}
        fights = s.pop('fights', 0)
        if not fights:
            return {}
        launches, hits, launch_km = s.pop('launches', 0), s.pop('hits', 0), s.pop('launch km', 0)
        over_g, flying = s.pop('over 9 g', 0), s.pop('flying', 1)
        out = {f'bvr/{k}': v / fights for k, v in s.items() if k != 'seconds'}
        for key in ('shot down', 'flew out of limits'):
            out[f'bvr/{key}'] = s.get(key, 0) / (self.A * fights)
        out.update({'bvr/fight length (s)': s.get('seconds', 0) / fights,
                    'bvr/launches per aircraft': launches / (self.A * fights),
                    'bvr/hits per launch': hits / launches if launches else 0.0,
                    'bvr/launch range (km)': launch_km / launches if launches else 0.0,
                    'bvr/over 9 g': over_g / flying, 'bvr/fights': fights})
        return out

    def _command(self, action):
        """The chosen options become targets for the flight controller; launch if asked and allowed."""
        pos = self._pos_si()
        rows = torch.arange(self.n, device=self.device)
        tidx = action[:, 4]
        ref = self._estimate()[rows, tidx]                                   # where I believe my chosen target is
        rel = ref - pos
        bearing = torch.atan2(rel[:, 1], rel[:, 0])
        self.target_heading = wrap_PI(bearing + self.heading_offsets[action[:, 0]])
        self.climb_cmd = self.climb_angles[action[:, 1]]
        self.target_vt = self.speeds[action[:, 2]]
        self._update_sensors(pos)
        launch = (action[:, 3] == 1) & self._can_launch(tidx)
        if launch.any():
            a = launch.nonzero().squeeze(-1)
            mask = torch.zeros(self.n * self.M, dtype=torch.bool, device=self.device)
            sl = a * self.M + self.used[a]
            mask[sl] = True
            self.slot_tidx[sl] = tidx[a]
            vel = self._vel_si()
            own = self.slot_owner
            tgt = self.enemies[own, self.slot_tidx]
            self.missiles.launch(mask, pos[own], vel[own], self.model.s[own, 4], self.model.s[own, 5])
            self.belief_pos = torch.where(mask[:, None], pos[tgt], self.belief_pos)
            self.belief_vel = torch.where(mask[:, None], vel[tgt], self.belief_vel)
            self.seeker = self.seeker & ~mask
            self.used[a] += 1
            self.last_launch[a] = self._t_rows()[a]
            self._rew[a] += self.config.reward_shot
            f = self.fight[a]
            self.tally[:, 0].index_add_(0, f, torch.ones(len(a), device=self.device))
            self.tally[:, 2].index_add_(0, f, (pos[self.enemies[a, tidx[a]]] - pos[a]).norm(dim=-1) / 1000)

    def scripted_action(self):
        """The red (enemy) flight's rule: each aircraft flies at the nearest enemy it knows of, level and fast, and launches
        at it inside its fight's launch range. For smoke tests only: the launch range check uses the true range, not
        the estimate. With scripted_pilot: bt the red flight is the 2-ship behaviour tree instead (envs/bvr_team_bt.py),
        which reads only red's own observation rows."""
        if self.bt is not None:
            return self.bt.act(self._obs())
        cfg = self.config
        pos = self._pos_si()
        est = self._estimate()
        d = (est - pos[:, None]).norm(dim=-1)
        d = torch.where(self.alive[self.enemies], d, torch.full_like(d, float('inf')))
        tidx = d.argmin(dim=1)
        rows = torch.arange(self.n, device=self.device)
        action = torch.zeros((self.n, 5), dtype=torch.long, device=self.device)
        action[:, 0] = cfg.heading_offsets_deg.index(0)
        action[:, 1] = cfg.climb_angles_deg.index(0)
        action[:, 2] = len(self.speeds) - 1
        true_rng = (pos[self.enemies[rows, tidx]] - pos).norm(dim=-1)
        action[:, 3] = (true_rng <= self.launch_range[self.fight]).long()
        action[:, 4] = tidx
        return action

    # ------------------------------------------------------------------ 0.2 s of flight
    def _protected_command(self):
        cfg, s = self.config, self.model.s
        alt = s[:, 2]
        g_max = self.climb_angles.max()
        low = -g_max + (g_max + math.radians(10)) * ((cfg.altitude_floor_ft + 4000 - alt) / 4000).clamp(0, 1)
        high = g_max - (g_max + math.radians(5)) * ((alt - (cfg.altitude_ceiling_ft - 3000)) / 3000).clamp(0, 1)
        climb_cmd = torch.minimum(torch.maximum(self.climb_cmd, low), high)
        heading = torch.where(alt < cfg.altitude_floor_ft, s[:, 5], self.target_heading)
        return climb_cmd, heading

    def _control_decision(self):
        cfg = self.config
        climb_cmd, heading = self._protected_command()
        for _ in range(self.ctrl_steps):
            self._sim_step(self.fcs.action(self.model, heading, climb_cmd, self.target_vt))
        ax, ay, az = self.model.get_acceleration()
        accel = torch.sqrt(ax ** 2 + ay ** 2 + az ** 2)
        self._count('over 9 g', (self.alive & (accel > 9 * 32.174)).sum())
        self._count('flying', self.alive.sum())
        self._lose(self.alive & (accel > cfg.acceleration_limit), 2)
        if self.record:
            self._record()

    def _lose(self, mask, cause):
        if mask.any():
            self._rew[mask] += self.config.reward_death
            self.cause[mask] = cause
            self.alive = self.alive & ~mask

    def _sim_step(self, a):
        cfg, m, ms = self.config, self.model, self.missiles
        s_prev, u_prev = m.s, m.u
        if hasattr(m, 'active'):
            m.active = self.alive.clone()
        m.update(a)
        broken = ~torch.isfinite(m.s).all(dim=1)
        keep = (self.alive & ~broken)[:, None]
        m.s, m.u = torch.where(keep, m.s, s_prev), torch.where(keep, m.u, u_prev)
        s = m.s
        speed = s[:, 6] * FT / MACH
        alpha, beta = torch.rad2deg(s[:, 7]), torch.rad2deg(s[:, 8])
        out = (broken | (s[:, 2] < cfg.altitude_limit) | (speed >= cfg.max_velocity) | (speed <= cfg.min_velocity)
               | (alpha < cfg.min_alpha) | (alpha > cfg.max_alpha) | (beta < cfg.min_beta) | (beta > cfg.max_beta))

        pos, vel = self._pos_si(), self._vel_si()
        self._update_sensors(pos, self.dt)
        flying = ms.is_alive
        target = self.enemies[self.slot_owner, self.slot_tidx]
        tgt_pos, tgt_vel = pos[target], vel[target]
        rel = tgt_pos - ms.pos
        dist = rel.norm(dim=-1).clamp(min=1.0)
        cos_off = (rel * ms.vel).sum(-1) / (dist * ms.vel.norm(dim=-1).clamp(min=1.0))
        self.seeker = flying & (dist <= self.seeker_range) & ((self.seeker & (cos_off >= self.gimbal_cos)) | (cos_off >= self.acquire_cos))
        if self.radar:
            # guided by its own seeker, or while its launcher (missile_support: own) or any linked flight member
            # (team) tracks its target; otherwise it flies on to where the target was heading
            support = self.track if self.team_support else self.lock
            self.guided = flying & (self.seeker | support[self.slot_owner, self.slot_tidx])
            g = self.guided[:, None]
            self.belief_pos = torch.where(g, tgt_pos, self.belief_pos + self.dt * self.belief_vel)
            self.belief_vel = torch.where(g, tgt_vel, self.belief_vel)
            hit = ms.step(tgt_pos, tgt_vel, self.alive[target], self.belief_pos, self.belief_vel)
        else:
            self.guided = flying
            hit = ms.step(tgt_pos, tgt_vel, self.alive[target])

        shot = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        if hit.any():
            shot[target[hit]] = True
            self._rew.index_add_(0, self.slot_owner[hit], torch.full((int(hit.sum()),), cfg.reward_kill, device=self.device))
            self.tally[:, 1].index_add_(0, self.fight[self.slot_owner[hit]], torch.ones(int(hit.sum()), device=self.device))
        if cfg.reward_evade:
            missed = flying & (ms.status == MissileModel.MISS) & (ms.end_reason != MissileModel.R_TARGET_DEAD)
            self._rew.index_add_(0, target[missed], torch.full((int(missed.sum()),), cfg.reward_evade, device=self.device))
        self._lose(self.alive & shot, 1)
        self._lose(self.alive & out, 2)

    # ------------------------------------------------------------------ what each aircraft sees
    def _obs(self):
        """
        Entity blocks, all relative to the aircraft itself (k = team_size):
          self (11)           altitude (5 km), roll sin cos, pitch sin cos, speed (mh), climb rate (mh), AoA sin,
                              missiles left (fraction of the largest load), time left (fraction), alive
          per wingman (10)    shown (alive and ally_state), link up now (and ally_info), direction from my heading sin cos, range (50 km),
                              altitude difference (5 km), its heading from mine sin cos, speed (mh), missiles left
          per enemy (16)      known (an estimate exists), tracked now (mine or a linked wingman's), in my own radar,
                              age of the estimate (60 s), alive, direction sin cos, range (50 km), closing speed (mh),
                              altitude difference (5 km), its heading from the line to me sin cos, speed (mh),
                              I can launch at it now, I am inside its radar cone (0 unless rwr), my flight's missiles flying at it (/2)
                              (direction..speed are the estimate: exact with enemy_info full)
          threat (7)          a missile I know of flies at me; the nearest one's direction sin cos, range (20 km),
                              closing speed (1000 m/s), altitude difference (5 km), its seeker is on me
          my missile (5)      one of mine flies; for the one nearest its target: range to it (20 km), seeker on,
                              supported now, supported only by a wingman (not by me or its seeker)
        """
        m, ms, M, k = self.model, self.missiles, self.M, self.k
        s = m.s
        pos, vel = self._pos_si(), self._vel_si()
        f = lambda x: x.float()
        rows = torch.arange(self.n, device=self.device)
        heading = s[:, 5]
        blocks = [torch.stack((
            s[:, 2] * FT / 5000, torch.sin(s[:, 3]), torch.cos(s[:, 3]), torch.sin(s[:, 4]), torch.cos(s[:, 4]),
            s[:, 6] * FT / MACH, vel[:, 2] / MACH, torch.sin(s[:, 7]), f(self.ammo - self.used) / M,
            1 - self._t_rows() / self.config.max_time, f(self.alive)), -1)]

        if k > 1:
            W = self.mates
            on = f(self.alive[W] & self.ally_state)                            # (n, k-1)
            wr = pos[W] - pos[:, None]
            wb = torch.atan2(wr[..., 1], wr[..., 0]) - heading[:, None]
            wh = s[W, 5] - heading[:, None]
            blocks.append(torch.stack((
                on, on * f(self.link & self.ally_info_row[:, None]), on * torch.sin(wb), on * torch.cos(wb), on * wr.norm(dim=-1) / 50000,
                on * wr[..., 2] / 5000, on * torch.sin(wh), on * torch.cos(wh), on * s[W, 6] * FT / MACH,
                on * f(self.ammo[W] - self.used[W]) / M), -1).reshape(self.n, -1))

        E = self.enemies
        est = self._estimate()
        er = est - pos[:, None]
        rng = er.norm(dim=-1).clamp(min=1.0)
        eb = torch.atan2(er[..., 1], er[..., 0]) - heading[:, None]
        e_heading = torch.atan2(self.est_vel[..., 1], self.est_vel[..., 0])
        aspect = e_heading - (torch.atan2(er[..., 1], er[..., 0]) + math.pi)
        closing = -((self.est_vel - vel[:, None]) * er).sum(-1) / rng
        can = torch.stack([self._can_launch(torch.full((self.n,), j, device=self.device)) for j in range(k)], -1)
        # enemy e = E[r, j] has me among its enemies at index (my slot in my flight), so lock[e, that] = e's radar has me
        inside = self.lock[E, (rows % k)[:, None].expand(-1, k)] & self.rwr
        target = self.enemies[self.slot_owner, self.slot_tidx]              # the aircraft each missile slot flies at
        fly = ms.is_alive
        # missiles flying at each aircraft (all from its enemies); seen from my side: my flight's missiles at enemy j
        at = torch.zeros(self.n, device=self.device).index_add_(0, target[fly], torch.ones(int(fly.sum()), device=self.device))
        on_it = at[E]
        known = torch.ones((self.n, k), device=self.device)
        blocks.append(torch.stack((
            known, f(self.track), f(self.lock), (self.est_age / 60).clamp(max=1.0), f(self.alive[E]),
            torch.sin(eb), torch.cos(eb), rng / 50000, closing / MACH, er[..., 2] / 5000,
            torch.sin(aspect), torch.cos(aspect), self.est_vel.norm(dim=-1) / MACH,
            f(can), f(inside), on_it / 2), -1).reshape(self.n, -1))

        def nearest(slots, visible):
            d = (pos[target] - ms.pos).norm(dim=-1)
            d = torch.where(visible, d, torch.full_like(d, float('inf')))[slots]
            best, jj = d.min(dim=1)
            return torch.isfinite(best), slots.gather(1, jj[:, None]).squeeze(1), best

        at_me = target[self.enemy_slots] == rows[:, None]
        warn_vis = fly & (self.seeker if self.warn_active_only else True)
        d_all = (pos[target] - ms.pos).norm(dim=-1)
        d_thr = torch.where(warn_vis, d_all, torch.full_like(d_all, float('inf')))[self.enemy_slots]
        d_thr = torch.where(at_me, d_thr, torch.full_like(d_thr, float('inf')))
        best, jj = d_thr.min(dim=1)
        warn = torch.isfinite(best)
        w = self.enemy_slots.gather(1, jj[:, None]).squeeze(1)
        w_rel = ms.pos[w] - pos
        w_off = torch.atan2(w_rel[:, 1], w_rel[:, 0]) - heading
        w_closing = -((ms.vel[w] - vel) * w_rel).sum(-1) / w_rel.norm(dim=-1).clamp(min=1.0)
        wf = f(warn)
        blocks.append(torch.stack((
            wf, wf * torch.sin(w_off), wf * torch.cos(w_off), wf * torch.nan_to_num(best, posinf=0.0) / 20000,
            wf * w_closing / 1000, wf * w_rel[:, 2] / 5000, wf * f(self.seeker[w])), -1))

        mine, o, o_rng = nearest(self.own_slots, fly)
        mf = f(mine)
        own_support = self.lock[self.slot_owner, self.slot_tidx]
        by_mate = self.guided & ~self.seeker & ~own_support
        blocks.append(torch.stack((
            mf, mf * torch.nan_to_num(o_rng, posinf=0.0) / 20000, mf * f(self.seeker[o]), mf * f(self.guided[o]),
            mf * f(by_mate[o])), -1))
        return torch.cat(blocks, -1)

    def _noisy(self, obs):
        std = getattr(self.config, 'obs_noise_std', 0.0)
        if not std:
            return obs
        if self._noise_idx is None:
            # continuous entries only (flags and counts stay exact); recomputed from the layout in _obs
            k = self.k
            idx = [0, 1, 2, 3, 4, 5, 6, 7]
            o = 11
            for _ in range(k - 1):
                idx += [o + i for i in (2, 3, 4, 5, 6, 7, 8)]
                o += 10
            for _ in range(k):
                idx += [o + i for i in (5, 6, 7, 8, 9, 10, 11, 12)]
                o += 16
            idx += [o + i for i in (1, 2, 3, 4, 5)]
            o += 7
            idx += [o + 1]
            self._noise_idx = torch.tensor(idx, device=obs.device)
        noise = torch.zeros_like(obs)
        noise[:, self._noise_idx] = torch.randn((obs.shape[0], len(self._noise_idx)), device=obs.device) * std
        return obs + noise * (obs != 0)

    # ------------------------------------------------------------------ recording
    def _record(self):
        """One frame every 0.2 s of the fights in self.record_envs (default fight 0); rows in fight order."""
        ms, M, A = self.missiles, self.M, self.A
        envs = torch.as_tensor(getattr(self, 'record_envs', [0]), device=self.device)
        rows = (envs[:, None] * A + torch.arange(A, device=self.device)).reshape(-1)
        slots = (rows[:, None] * M + torch.arange(M, device=self.device)).reshape(-1)
        s = self.model.s[rows]
        c = lambda x: x.detach().cpu().numpy()
        self.trace.append(dict(
            t=(len(self.trace) + 1) * self.ctrl_steps * self.dt,
            pos=c(self._pos_si()[rows]), att=c(s[:, 3:6]), vt=c(s[:, 6]), alt_ft=c(s[:, 2]), alive=c(self.alive[rows]),
            lock=c(self.lock[rows]), track=c(self.track[rows]), link=c(self.link[rows]),
            m_pos=c(ms.pos[slots]), m_status=c(ms.status[slots]), m_seeker=c(self.seeker[slots]),
            m_guided=c(self.guided[slots]), m_target=c(self.enemies[self.slot_owner, self.slot_tidx][slots]),
            action=c(self.action[rows]), used=c(self.used[rows]), fight_t=c(self.t[envs])))
