import math
import os
import sys
import gym
import numpy as np
import torch
sys.path.append(os.path.dirname(os.path.realpath(__file__)))
from models.F16_model import F16Model
from models.F16.F16_fcs import F16FlightControl
from models.missile_model import MissileModel, AIM120C
from utils.utils import parse_config, wrap_PI
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
from algorithms.ppo.ppo_actor import PPOActor

FT = 0.3048       # m per ft; the aircraft model works in feet, the missile model in metres
MACH = 340.0      # m/s, the "mh" speed unit used by the other envs
NUM_OBS = 32


class _ControlPolicyArgs:
    """Network settings of the trained control policy (scripts/train_control_final_lp.sh)."""
    gain = 0.01
    hidden_size = '128 128'
    act_hidden_size = '128 128'
    activation_id = 1
    use_feature_normalization = True
    use_recurrent_policy = True
    recurrent_hidden_size = 128
    recurrent_hidden_layers = 1
    use_prior = False


def ned_velocity(s):
    """(north, east, up) velocity in ft/s from the aircraft state, the same as the first three outputs of nlplant."""
    sphi, cphi = torch.sin(s[:, 3]), torch.cos(s[:, 3])
    sth, cth = torch.sin(s[:, 4]), torch.cos(s[:, 4])
    spsi, cpsi = torch.sin(s[:, 5]), torch.cos(s[:, 5])
    U = s[:, 6] * torch.cos(s[:, 7]) * torch.cos(s[:, 8])
    V = s[:, 6] * torch.sin(s[:, 8])
    W = s[:, 6] * torch.sin(s[:, 7]) * torch.cos(s[:, 8])
    north = U * cth * cpsi + V * (sphi * cpsi * sth - cphi * spsi) + W * (cphi * sth * cpsi + sphi * spsi)
    east = U * cth * spsi + V * (sphi * spsi * sth + cphi * cpsi) + W * (cphi * sth * spsi - sphi * cpsi)
    up = U * sth - V * sphi * cth - W * cphi * cth
    return torch.stack((north, east, up), dim=-1)


class BVREnv(gym.Env):
    """
    Beyond-visual-range 1v1: in each of num_envs parallel fights, a red and a blue F-16 start tens of km apart,
    each carrying medium-range radar missiles.

    Two levels of control:
    - high level (the policy being trained), once a second: which way to fly relative to the enemy, climb angle,
      speed, and whether to launch a missile;
    - low level, every 0.2 s: the trained control policy turns those targets into throttle and control surfaces.

    An aircraft is lost when a missile hits it or it leaves the flight limits the control policy was trained under.
    A fight ends when both are lost, when one is lost and no missile is still flying, when neither has missiles
    left to decide it, or at max_time. Every ending is reported as `done`, and the env restarts that fight
    right away, so the observation returned with done is the first one of the next fight.

    Rows are aircraft: row 2i is red and row 2i+1 blue in fight i. With opponent 'self' both rows are agents of
    the policy (num_agents = 2); with opponent 'scripted' only red is (num_agents = 1) and blue follows a rule.
    """

    def __init__(self, num_envs=1, config='bvr_selfplay', model='F16', random_seed=None, device="cuda:0", overrides=None):
        super().__init__()
        self.config = cfg = parse_config(config)
        for key, value in (overrides or {}).items():       # change config values for a probe or an evaluation
            setattr(cfg, key, value)
        self.device = torch.device(device)
        self.num_envs = num_envs
        self.n = n = 2 * num_envs
        if random_seed is not None:
            torch.manual_seed(random_seed)
            torch.cuda.manual_seed_all(random_seed)
            np.random.seed(random_seed)
        dev = self.device
        # starting conditions come from their own generator, so a seed gives the same fights whatever else
        # (model construction, network initialisation) has drawn from torch's global generator
        # starting conditions come from a CPU generator on every device, so a seed gives the same fights on the CPU and
        # the GPU (a CUDA generator draws a different stream); on the CPU nothing changes
        self.gen = torch.Generator()
        if random_seed is not None:
            self.gen.manual_seed(random_seed)
        else:
            self.gen.seed()

        # aircraft: 'nlplant' = NeuralPlane's F-16 on the GPU (training), 'jsbsim' = LAG's JSBSim F-16 on the CPU (checking transfer)
        if getattr(cfg, 'aircraft_model', 'nlplant') == 'lag_f16':
            from models.lag_f16 import LAGF16Model
            self.model = LAGF16Model(cfg, n, dev)
        elif getattr(cfg, 'aircraft_model', 'nlplant') == 'jsbsim':
            from models.jsbsim_f16_model import JSBSimF16Model
            self.model = JSBSimF16Model(cfg, n, dev)
        else:
            self.model = F16Model(cfg, n, dev, None)
        self.dt = self.model.dt
        # simulation steps per 0.2 s control interval: 10 at NeuralPlane's 0.02 s, 12 at JSBSim's 1/60 s
        self.ctrl_steps = round(getattr(cfg, 'control_interval', 0.2) / self.dt)
        self.ammo = torch.tensor(cfg.missiles, device=dev).repeat(num_envs)       # missiles carried, per aircraft
        self.M = M = max(max(cfg.missiles), 1)
        self.missiles = MissileModel(n * M, dev, self.dt, {**AIM120C, **getattr(cfg, 'missile_params', {})})
        rows = torch.arange(n, device=dev)
        self.enemy = rows ^ 1
        self.slot_owner = torch.arange(n * M, device=dev) // M                    # missile slot -> launching aircraft
        self.slot_target = self.enemy[self.slot_owner]
        self.own_slots = rows[:, None] * M + torch.arange(M, device=dev)          # aircraft -> its missile slots
        self.threat_slots = self.own_slots[self.enemy]                            # aircraft -> slots aimed at it

        self.opponent = cfg.opponent
        self.num_agents = 2 if self.opponent == 'self' else 1
        self.learner = rows if self.opponent == 'self' else rows[::2]
        # supervised fire control (algorithms/utils/sl_memory.py): with sl_track on (the runner sets it for --sl-fire),
        # each step leaves in sl_events the learner's launches (missile slot, index into the learner's observations)
        # and the missiles that hit or failed (slot, hit), read before finished fights restart
        self.sl_track = False
        self.sl_events = None
        self.row_to_learner = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.row_to_learner[self.learner] = torch.arange(len(self.learner), device=dev)
        rad = lambda x: torch.deg2rad(torch.tensor(x, dtype=torch.float32, device=dev))
        self.heading_offsets = rad(cfg.heading_offsets_deg)
        self.climb_angles = rad(cfg.climb_angles_deg)
        self.speeds = torch.tensor(cfg.speeds_fps, dtype=torch.float32, device=dev)
        # obs_prev_choice: 4 more observations, the heading / climb / speed options chosen at the last decision (none at
        # a fight's start), so the policy knows what it is committed to (for reward_switch)
        self.prev_obs = bool(getattr(cfg, 'obs_prev_choice', False))
        NOBS = NUM_OBS + (4 if self.prev_obs else 0)
        self.num_observation = NOBS
        self.num_actions = 4
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(NOBS,))
        # action_mode: 'discrete' (default) = one option from each list; 'continuous' = four numbers in [-1, 1]:
        # heading offset from the direction of the enemy (x 180 deg), climb angle (x the largest listed climb angle),
        # speed (-1..1 over the listed range) and launch (> 0). A deterministic continuous policy is a continuous function
        # of what it observes, so a tiny difference between two simulations makes a tiny difference in the command,
        # where choosing the most probable of a few options jumps between them at a tie (renders/lag_transfer/robust).
        self.continuous = getattr(cfg, 'action_mode', 'discrete') == 'continuous'
        assert not (self.continuous and (self.prev_obs or getattr(cfg, 'reward_switch', 0.0))), \
            'obs_prev_choice / reward_switch are for discrete options'
        if self.continuous:
            self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,))
        else:
            self.action_space = gym.spaces.MultiDiscrete([len(self.heading_offsets), len(self.climb_angles), len(self.speeds), 2])

        # low level: 'fcs' = the classical flight controller (models/F16/F16_fcs.py), 'policy' = the trained control policy
        # (trained only on the NeuralPlane F-16, nlplant; on lag_f16 / jsbsim it runs as a transfer test, renders/lag_transfer/scripts/policy_in_lag.py)
        self.fcs = None
        if getattr(cfg, 'controller', 'policy') == 'fcs':
            self.fcs = F16FlightControl(n, dev, self.dt, getattr(cfg, 'fcs_params', None))
        else:
            self.controller = PPOActor(_ControlPolicyArgs(), gym.spaces.Box(low=-np.inf, high=np.inf, shape=(22,)),
                                       gym.spaces.Box(low=-np.inf, high=np.inf, shape=(4,)), device=dev)
            path = os.path.join(os.path.dirname(os.path.realpath(__file__)), cfg.control_policy)
            self.controller.load_state_dict(torch.load(path, map_location=dev))
            self.controller.eval()

        self.radar = cfg.radar
        self.lock_range = cfg.radar_range_km * 1000.0 if self.radar else float('inf')
        self.lock_cos = math.cos(math.radians(cfg.radar_gimbal_deg if self.radar else cfg.max_launch_angle_deg))
        self.seeker_range = cfg.seeker_range_km * 1000.0
        self.acquire_cos = math.cos(math.radians(cfg.seeker_acquire_deg))
        self.gimbal_cos = math.cos(math.radians(cfg.seeker_gimbal_deg))
        self.warn_active_only = cfg.missile_warning == 'active'

        z = lambda *shape, dtype=torch.float32: torch.zeros(shape, dtype=dtype, device=dev)
        self.alive = z(n, dtype=torch.bool)
        self.cause = z(n, dtype=torch.long)            # how an aircraft was lost: 0 not lost, 1 shot down, 2 flight limits
        self.t = z(num_envs)                           # s since the fight started
        self.used = z(n, dtype=torch.long)             # missiles launched so far
        self.last_launch = z(n)
        self.lock = z(n, dtype=torch.bool)             # the enemy is inside my radar's range and scan cone
        self.target_heading, self.target_vt, self.climb_cmd = z(n), z(n), z(n)
        self.trim = z(n)                               # slow correction of the pitch target, rad
        self.ll_rnn, self.ll_masks = z(n, 1, 128), torch.ones((n, 1), device=dev)
        self.ll_prev, self.ll_first = z(n, 4), torch.ones(n, dtype=torch.bool, device=dev)
        self.belief_pos, self.belief_vel = z(n * M, 3), z(n * M, 3)   # where each missile thinks its target is
        self.seeker = z(n * M, dtype=torch.bool)       # the missile's own radar is locked on
        self.launch_range = z(num_envs)                # m, for the scripted opponent
        self.tactic = z(num_envs, dtype=torch.bool)    # scripted opponent evades in this fight (config scripted_tactic)
        # scripted_pilot: bt = the behaviour-tree opponent (envs/bvr_bt.py), a new pilot drawn for every fight
        # scripted_pilot: league = blue drawn each fight from the tree and a pool of frozen checkpoints (envs/bvr_league.py)
        self.bt = None
        self.league = None
        if getattr(cfg, 'scripted_pilot', 'rule') in ('bt', 'league'):
            try:
                from .bvr_bt import BVRBehaviorTree
            except ImportError:                          # bvr_env imported as a top-level module
                from bvr_bt import BVRBehaviorTree
            self.bt = BVRBehaviorTree(self)
        if getattr(cfg, 'scripted_pilot', 'rule') == 'league':
            try:
                from .bvr_league import BVRLeague
            except ImportError:
                from bvr_league import BVRLeague
            self.league = BVRLeague(self)
        self.tally = z(num_envs, 3)                    # per fight: launches, hits, sum of launch ranges (km)
        self._rew = z(n)
        self.action = z(n, 4, dtype=torch.long)        # the last options chosen, for the trace
        self.has_prev = torch.zeros(n, dtype=torch.bool, device=dev)    # a decision was made in this fight already
        # how the fights that ended on the last step ended: 0 still going, 1 only red left, 2 only blue left, 3 both lost, 4 draw
        self.outcome = z(num_envs, dtype=torch.long)
        self.stats = {}
        self.record = False                            # keep a trace of fight 0 for plots and Tacview
        self.trace = []
        self._reset(torch.ones(num_envs, dtype=torch.bool, device=dev))

    # ------------------------------------------------------------------ helpers
    def _pos_si(self):
        return self.model.s[:, :3] * FT

    def _vel_si(self):
        return ned_velocity(self.model.s) * FT

    def _uniform(self, bounds, size):
        return bounds[0] + (bounds[1] - bounds[0]) * torch.rand(size, generator=self.gen).to(self.device)

    def _update_lock(self, pos):
        """Radar lock (or, without radar, the launch cone): enemy within range and within the cone around the nose."""
        s = self.model.s
        nose = torch.stack((torch.cos(s[:, 4]) * torch.cos(s[:, 5]), torch.cos(s[:, 4]) * torch.sin(s[:, 5]), torch.sin(s[:, 4])), -1)
        rel = pos[self.enemy] - pos
        dist = rel.norm(dim=-1).clamp(min=1.0)
        self.lock = self.alive & self.alive[self.enemy] & (dist <= self.lock_range) & ((rel * nose).sum(-1) / dist >= self.lock_cos)

    def _can_launch(self):
        return (self.alive & self.alive[self.enemy] & self.lock & (self.used < self.ammo)
                & (self.t.repeat_interleave(2) - self.last_launch >= self.config.min_launch_interval))

    def _count(self, key, value):
        self.stats[key] = self.stats.get(key, 0) + float(value)

    # ------------------------------------------------------------------ reset
    def _reset(self, env_mask):
        """Start new fights in the masked envs."""
        cfg, m = self.config, self.model
        E = int(env_mask.sum())
        if E == 0:
            return
        rows = env_mask.repeat_interleave(2)
        bearing = self._uniform((-math.pi, math.pi), E)                      # direction from red to blue
        dist = self._uniform(cfg.init_range_km, E) * 1000.0 / FT
        err = math.radians(cfg.init_heading_error_deg)
        s = torch.zeros((2 * E, m.num_states), device=self.device)
        s[1::2, 0], s[1::2, 1] = dist * torch.cos(bearing), dist * torch.sin(bearing)
        s[:, 2] = self._uniform(cfg.init_altitude_ft, 2 * E)
        s[0::2, 5] = wrap_PI(bearing + self._uniform((-err, err), E))
        s[1::2, 5] = wrap_PI(bearing + math.pi + self._uniform((-err, err), E))
        s[:, 6] = self._uniform(cfg.init_vt_fps, 2 * E)
        u = torch.zeros((2 * E, m.num_controls), device=self.device)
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
        self.ll_rnn[rows], self.ll_first[rows], self.trim[rows] = 0.0, True, 0.0
        self.has_prev[rows] = False
        if self.fcs is not None:
            self.fcs.reset(rows)
        slots = rows.repeat_interleave(self.M)
        self.missiles.reset(slots)
        self.seeker[slots] = False
        self.launch_range[env_mask] = self._uniform(cfg.scripted_launch_range_km, E) * 1000.0
        p_tac = getattr(cfg, 'scripted_tactic', 0.0)
        if p_tac:
            self.tactic[env_mask] = self._uniform((0.0, 1.0), E) < p_tac
        if self.bt is not None:
            self.bt.reset(env_mask)
        if self.league is not None:                      # scores the fights that just ended, then draws blue pilots
            self.league.reset(env_mask)
        self.tally[env_mask] = 0.0
        self._update_lock(self._pos_si())

    def reset(self):
        self._reset(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))
        self.stats, self.trace = {}, []
        return self._noisy(self._obs())[self.learner]

    # observations that are 0/1 flags or counts get no noise; the nearest-missile (22-26) and own-missile (29) values
    # only while there is such a missile (their flags 21 and 28)
    _NOISY = [0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 15, 16, 17, 18, 22, 23, 24, 25, 26, 29]

    def _noisy(self, obs):
        """Observation noise for training (config obs_noise_std, default 0): Gaussian noise of that standard deviation on
        the continuous observations, so the policy's choices don't hinge on differences far below it. Only what
        reset() and step() hand to the learner gets it; evaluation tools reading _obs() see clean values."""
        std = getattr(self.config, 'obs_noise_std', 0.0)
        if not std:
            return obs
        noise = torch.zeros_like(obs)
        idx = torch.tensor(self._NOISY, device=obs.device)
        noise[:, idx] = torch.randn((obs.shape[0], len(self._NOISY)), device=obs.device) * std
        noise[:, 22:27] *= obs[:, 21:22]
        noise[:, 29] *= obs[:, 28]
        return obs + noise

    # ------------------------------------------------------------------ one decision of the BVR policy
    @torch.no_grad()
    def step(self, action):
        """action: (num_envs * num_agents, 4) indices into the heading, climb-angle and speed lists, and launch (0/1)."""
        action = action.float().clamp(-1.0, 1.0) if self.continuous else action.long()
        if self.opponent != 'self':
            full = self.scripted_action()
            full[self.learner] = action
            action = full
        self._rew = torch.zeros(self.n, device=self.device)
        if self.sl_track:
            sl_st0 = self.missiles.status.clone()
        # reward_switch (config, default 0, e.g. -0.2): for each of the heading / climb / speed options changed from the
        # last decision, so between options that are about equally good the policy keeps the one it has
        rs = getattr(self.config, 'reward_switch', 0.0)
        if rs:
            changed = (action[:, :3] != self.action[:, :3]).sum(-1).float() * self.has_prev.float()
            self._rew += rs * changed
        self.action = action
        self.has_prev = self.alive.clone()
        self._command(action)
        for _ in range(self.config.decision_repeat):
            self._control_decision()
        self.t += self.config.decision_repeat * self.ctrl_steps * self.dt

        # is the fight over?
        alive = self.alive.view(-1, 2)
        flying = self.missiles.is_alive.view(self.num_envs, -1).any(dim=1)
        empty = (self.used >= self.ammo).view(-1, 2).all(dim=1)
        both, none = alive.all(dim=1), ~alive.any(dim=1)
        timeout = self.t >= self.config.max_time
        end = (~both & ~flying) | (both & empty & ~flying) | timeout
        self.outcome = end * torch.where(both, 4, torch.where(none, 3, torch.where(alive[:, 0], 1, 2)))
        # reward_draw (config, default 0; bvr_league.yaml -50): to both aircraft when time runs out with both alive, so
        # "shoot once, dodge, then keep away" is not free (trained policies drew 99% against each other, WORKLOG s. 16)
        rd = getattr(self.config, 'reward_draw', 0.0)
        if rd:
            self._rew[(both & timeout).repeat_interleave(2)] += rd
        if end.any():
            self._count('fights', end.sum())
            self._count('one side lost', (end & ~both & ~none).sum())
            self._count('both lost', (end & none).sum())
            self._count('draw, time ran out', (end & both & timeout).sum())
            self._count('draw, missiles spent', (end & both & ~timeout).sum())
            lost = self.cause[end.repeat_interleave(2)]
            self._count('shot down', (lost == 1).sum())
            self._count('flew out of limits', (lost == 2).sum())
            self._count('seconds', self.t[end].sum())
            for key, value in zip(('launches', 'hits', 'launch km'), self.tally[end].sum(dim=0)):
                self._count(key, value)
        reward = self._rew
        if self.sl_track:
            st, MM = self.missiles.status, MissileModel
            mine = self.row_to_learner[self.slot_owner] >= 0
            new = mine & (sl_st0 == MM.INACTIVE) & (st != MM.INACTIVE)
            fin = (st == MM.HIT) | (st == MM.MISS)
            resolved = mine & fin & (sl_st0 != MM.HIT) & (sl_st0 != MM.MISS)
            ns, rs = new.nonzero().squeeze(-1), resolved.nonzero().squeeze(-1)
            # 5th: the resolved missile's fight was against a pool member (league), for the hit rate by opponent
            pool = (self.league.pilot[self.slot_owner[rs] // 2] >= 0) if self.league is not None else None
            self.sl_events = (ns, self.row_to_learner[self.slot_owner[ns]], rs, st[rs] == MM.HIT, pool)
        self._reset(end)
        done = end.repeat_interleave(2)[self.learner]
        zeros = torch.zeros_like(done)
        return self._noisy(self._obs())[self.learner], reward[self.learner], done, zeros, zeros, {}

    def pop_stats(self):
        """Averages over the fights finished since the last call."""
        s, self.stats = self.stats, {}
        fights = s.pop('fights', 0)
        if not fights:
            return {}
        launches, hits, launch_km = s.pop('launches', 0), s.pop('hits', 0), s.pop('launch km', 0)
        over_g, flying = s.pop('over 9 g', 0), s.pop('flying', 1)
        out = {f'bvr/{k}': v / fights for k, v in s.items() if k != 'seconds'}
        for k in ('shot down', 'flew out of limits'):
            out[f'bvr/{k}'] = s.get(k, 0) / (2 * fights)      # share of aircraft, not of fights
        out.update({'bvr/fight length (s)': s.get('seconds', 0) / fights, 'bvr/launches per aircraft': launches / (2 * fights),
                    'bvr/hits per launch': hits / launches if launches else 0.0,
                    'bvr/launch range (km)': launch_km / launches if launches else 0.0,
                    'bvr/over 9 g': over_g / flying, 'bvr/fights': fights})        # share of flight time
        if self.league is not None:
            out.update(self.league.pop_stats())
        return out

    def _command(self, action):
        """Turn the chosen options into targets for the control policy, and launch if asked and allowed."""
        pos = self._pos_si()
        rel = pos[self.enemy] - pos
        bearing = torch.atan2(rel[:, 1], rel[:, 0])
        if self.continuous:
            self.target_heading = wrap_PI(bearing + action[:, 0] * math.pi)
            self.climb_cmd = action[:, 1] * self.climb_angles.abs().max()
            lo, hi = self.speeds.min(), self.speeds.max()
            self.target_vt = lo + (action[:, 2] + 1) / 2 * (hi - lo)
        else:
            self.target_heading = wrap_PI(bearing + self.heading_offsets[action[:, 0]])
            self.climb_cmd = self.climb_angles[action[:, 1]]
            self.target_vt = self.speeds[action[:, 2]]
        self._update_lock(pos)
        launch = ((action[:, 3] > 0) if self.continuous else (action[:, 3] == 1)) & self._can_launch()
        if launch.any():
            a = launch.nonzero().squeeze(-1)
            mask = torch.zeros(self.n * self.M, dtype=torch.bool, device=self.device)
            mask[a * self.M + self.used[a]] = True
            vel = self._vel_si()
            own, tgt = self.slot_owner, self.slot_target
            self.missiles.launch(mask, pos[own], vel[own], self.model.s[own, 4], self.model.s[own, 5])
            self.belief_pos = torch.where(mask[:, None], pos[tgt], self.belief_pos)
            self.belief_vel = torch.where(mask[:, None], vel[tgt], self.belief_vel)
            self.seeker = self.seeker & ~mask
            self.used[a] += 1
            self.last_launch[a] = self.t[a // 2]
            self._rew[a] += self.config.reward_shot
            self.tally[:, 0].index_add_(0, a // 2, torch.ones(len(a), device=self.device))
            self.tally[:, 2].index_add_(0, a // 2, rel[a].norm(dim=-1) / 1000)

    def scripted_action(self):
        """A simple opponent: fly straight at the enemy, level and fast, and launch inside launch_range."""
        if self.league is not None:
            obs = self._obs()
            return self.league.act(obs, self.bt.act(obs))
        if self.bt is not None:
            return self.bt.act(self._obs())
        action = torch.zeros((self.n, 4), dtype=torch.long, device=self.device)
        action[:, 0] = self.config.heading_offsets_deg.index(0)
        action[:, 1] = self.config.climb_angles_deg.index(0)
        action[:, 2] = len(self.speeds) - 1
        pos = self._pos_si()
        action[:, 3] = ((pos[self.enemy] - pos).norm(dim=-1) <= self.launch_range.repeat_interleave(2)).long()
        if getattr(self.config, 'scripted_tactic', 0.0) and not self.continuous:
            # in the fights drawn for it (self.tactic), react like a simple BVR pilot (compare_fights.py 'tactic'):
            # beam an incoming missile (90 deg off, descending), crank 60 deg while its own missile flies
            obs = self._obs()
            H = self.config.heading_offsets_deg.index
            warned, guiding = obs[:, 21] > 0.5, obs[:, 28] > 0.5
            right = obs[:, 11] >= 0                                   # keep the enemy on the side it already is
            beam = torch.where(right, H(-90), H(90))
            crank = torch.where(right, H(-60), H(60))
            on = self.tactic.repeat_interleave(2)
            action[:, 0] = torch.where(on & warned, beam, torch.where(on & guiding, crank, action[:, 0]))
            action[:, 1] = torch.where(on & warned, self.config.climb_angles_deg.index(-10), action[:, 1])
            action[:, 2] = torch.where(on & guiding & ~warned, 1, action[:, 2])
        if self.continuous:
            # the same rule in the continuous form: straight at the enemy, level, fastest, launch when in range
            cont = torch.zeros((self.n, 4), device=self.device)
            cont[:, 2] = 1.0
            cont[:, 3] = action[:, 3].float() * 2 - 1
            return cont
        return action

    # ------------------------------------------------------------------ one decision of the control policy (0.2 s)
    def _protected_command(self):
        """The climb angle and heading actually passed down, after the altitude protection."""
        cfg, s = self.config, self.model.s
        alt = s[:, 2]
        # keep the commanded climb angle away from the floor and the ceiling
        g_max = self.climb_angles.max()
        low = -g_max + (g_max + math.radians(10)) * ((cfg.altitude_floor_ft + 4000 - alt) / 4000).clamp(0, 1)
        high = g_max - (g_max + math.radians(5)) * ((alt - (cfg.altitude_ceiling_ft - 3000)) / 3000).clamp(0, 1)
        climb_cmd = torch.minimum(torch.maximum(self.climb_cmd, low), high)
        # below the floor: stop turning and climb, like the F-16's automatic ground-collision avoidance (wings level, pull up)
        heading = torch.where(alt < cfg.altitude_floor_ft, s[:, 5], self.target_heading)
        return climb_cmd, heading

    def _control_obs(self, climb_cmd, heading):
        """The control policy's 22 inputs (ControlTask.get_obs); its pitch target is set from the commanded climb angle."""
        cfg, m = self.config, self.model
        s, u = m.s, m.u
        alt, vt = s[:, 2], s[:, 6]
        # the control policy tracks a nose attitude: to fly a climb angle, the nose sits above it by the angle of
        # attack (its part in the vertical plane). The policy was trained to get within 5 deg of its target, not to
        # hold it, and settles 1-2 deg high; a slow trim (the climb-angle error, integrated) takes that offset out.
        climb = torch.asin((ned_velocity(s)[:, 2] / vt.clamp(min=1.0)).clamp(-1, 1))
        step = self.ctrl_steps * self.dt
        self.trim = (self.trim + cfg.climb_trim_gain * (climb_cmd - climb) * step).clamp(-math.radians(5), math.radians(5))
        pitch_cmd = climb_cmd + s[:, 7] * torch.cos(s[:, 3]) + self.trim
        eas2tas = m.get_EAS2TAS()
        obs = torch.stack((
            wrap_PI(s[:, 4] - pitch_cmd), wrap_PI(s[:, 5] - heading), (vt - self.target_vt) * FT / MACH,
            alt * FT / 5000, torch.sin(s[:, 3]), torch.cos(s[:, 3]), torch.sin(s[:, 4]), torch.cos(s[:, 4]),
            m.get_TAS() / eas2tas * FT / MACH, torch.sin(s[:, 7]), torch.cos(s[:, 7]), torch.sin(s[:, 8]), torch.cos(s[:, 8]),
            s[:, 9], s[:, 10], s[:, 11], u[:, 0] / 0.225 / 76300 * FT, u[:, 1] / 45, u[:, 2] / 45, u[:, 3] / 45, u[:, 4] / 45,
            eas2tas), dim=-1)
        return obs + torch.randn_like(obs) * cfg.noise_scale

    def _control_decision(self):
        """0.2 s of flight: the low-level controller turns the heading, climb-angle and speed targets into controls."""
        cfg = self.config
        climb_cmd, heading = self._protected_command()
        if self.fcs is not None:
            # classical flight controller, a new control output every simulation step
            for _ in range(self.ctrl_steps):
                self._sim_step(self.fcs.action(self.model, heading, climb_cmd, self.target_vt))
        else:
            # trained control policy: one decision, held for the control interval, through its command low-pass filter
            a, _, self.ll_rnn = self.controller(self._control_obs(climb_cmd, heading), self.ll_rnn, self.ll_masks, deterministic=True)
            a = a.clamp(-1, 1)
            smooth = a.clone()
            smooth[:, 1:4] = self.ll_prev[:, 1:4] + cfg.command_lowpass * (a[:, 1:4] - self.ll_prev[:, 1:4])
            a = torch.where(self.ll_first[:, None], a, smooth)
            self.ll_prev, self.ll_first = a, torch.zeros_like(self.ll_first)
            for _ in range(self.ctrl_steps):
                self._sim_step(a)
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
        """One 0.02 s step of every aircraft and every missile."""
        cfg, m, ms = self.config, self.model, self.missiles
        s_prev, u_prev = m.s, m.u
        if hasattr(m, 'active'):
            m.active = self.alive.clone()                 # JSBSim: don't spend time flying lost aircraft
        m.update(a)
        broken = ~torch.isfinite(m.s).all(dim=1)
        keep = (self.alive & ~broken)[:, None]            # a lost aircraft stays where it was lost
        m.s, m.u = torch.where(keep, m.s, s_prev), torch.where(keep, m.u, u_prev)
        s = m.s
        speed = s[:, 6] * FT / MACH
        alpha, beta = torch.rad2deg(s[:, 7]), torch.rad2deg(s[:, 8])
        out = (broken | (s[:, 2] < cfg.altitude_limit) | (speed >= cfg.max_velocity) | (speed <= cfg.min_velocity)
               | (alpha < cfg.min_alpha) | (alpha > cfg.max_alpha) | (beta < cfg.min_beta) | (beta > cfg.max_beta))

        pos, vel = self._pos_si(), self._vel_si()
        self._update_lock(pos)
        flying = ms.is_alive
        tgt_pos, tgt_vel = pos[self.slot_target], vel[self.slot_target]
        rel = tgt_pos - ms.pos
        dist = rel.norm(dim=-1).clamp(min=1.0)
        cos_off = (rel * ms.vel).sum(-1) / (dist * ms.vel.norm(dim=-1).clamp(min=1.0))
        self.seeker = flying & (dist <= self.seeker_range) & ((self.seeker & (cos_off >= self.gimbal_cos)) | (cos_off >= self.acquire_cos))
        if self.radar:
            # guided by its own seeker or by the launching aircraft's radar; otherwise it flies to where the target was heading
            guided = (self.seeker | self.lock[self.slot_owner])[:, None]
            self.belief_pos = torch.where(guided, tgt_pos, self.belief_pos + self.dt * self.belief_vel)
            self.belief_vel = torch.where(guided, tgt_vel, self.belief_vel)
            hit = ms.step(tgt_pos, tgt_vel, self.alive[self.slot_target], self.belief_pos, self.belief_vel)
        else:
            hit = ms.step(tgt_pos, tgt_vel, self.alive[self.slot_target])

        shot = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        if hit.any():
            shot[self.slot_target[hit]] = True
            self._rew.index_add_(0, self.slot_owner[hit], torch.full((int(hit.sum()),), cfg.reward_kill, device=self.device))
            self.tally[:, 1].index_add_(0, self.slot_owner[hit] // 2, torch.ones(int(hit.sum()), device=self.device))
        if cfg.reward_evade:
            missed = flying & (ms.status == MissileModel.MISS) & (ms.end_reason != MissileModel.R_TARGET_DEAD)
            self._rew.index_add_(0, self.slot_target[missed], torch.full((int(missed.sum()),), cfg.reward_evade, device=self.device))
        self._lose(self.alive & shot, 1)
        self._lose(self.alive & out, 2)

    # ------------------------------------------------------------------ what the BVR policy sees
    def _obs(self):
        """
        observation (dim 32), all relative to the aircraft itself:
            0     altitude                         (unit: 5 km)
            1-4   roll sin, cos; pitch sin, cos
            5     speed                            (unit: mh = 340 m/s)
            6     climb rate                       (unit: mh)
            7     angle of attack sin
            8     missiles left                    (fraction of the largest loadout)
            9     can launch now                   (0/1)
            10    enemy still flying               (0/1)
            11-12 direction of the enemy from my heading, sin, cos (horizontal)
            13-14 enemy's heading from the direction pointing at me, sin, cos (0 = flying straight at me)
            15    range to the enemy               (unit: 50 km)
            16    closing speed                    (unit: mh)
            17    enemy altitude minus mine        (unit: 5 km)
            18    enemy speed                      (unit: mh)
            19    enemy is inside my radar cone and range (0/1)
            20    I am inside the enemy's          (0/1)
            21    a missile I know of is flying at me (0/1); 22-27 describe the nearest one, else 0
            22-23 direction of that missile from my heading, sin, cos
            24    range to it                      (unit: 20 km)
            25    its closing speed                (unit: 1000 m/s)
            26    its altitude minus mine          (unit: 5 km)
            27    its own seeker is locked on me   (0/1)
            28    one of my missiles is flying (0/1); 29-30 describe the one nearest its target, else 0
            29    its range to the target          (unit: 20 km)
            30    its own seeker is locked on      (0/1)
            31    time left                        (fraction of max_time)
        """
        m, ms, M = self.model, self.missiles, self.M
        s, e = m.s, self.enemy
        pos, vel = self._pos_si(), self._vel_si()
        f = lambda x: x.float()
        rel = pos[e] - pos
        rng = rel.norm(dim=-1).clamp(min=1.0)
        bearing = torch.atan2(rel[:, 1], rel[:, 0])
        off = bearing - s[:, 5]
        aspect = s[e, 5] - (bearing + math.pi)
        closing = -((vel[e] - vel) * rel).sum(-1) / rng

        def nearest(slots, visible):
            """Among each aircraft's listed missile slots, the visible one nearest its target: (any, slot, range)."""
            d = (pos[self.slot_target] - ms.pos).norm(dim=-1)
            d = torch.where(visible, d, torch.full_like(d, float('inf')))[slots]
            best, j = d.min(dim=1)
            return torch.isfinite(best), slots.gather(1, j[:, None]).squeeze(1), best

        warn, w, w_rng = nearest(self.threat_slots, ms.is_alive & (self.seeker if self.warn_active_only else True))
        w_rel = ms.pos[w] - pos
        w_off = torch.atan2(w_rel[:, 1], w_rel[:, 0]) - s[:, 5]
        w_closing = -((ms.vel[w] - vel) * w_rel).sum(-1) / w_rel.norm(dim=-1).clamp(min=1.0)
        mine, o, o_rng = nearest(self.own_slots, ms.is_alive)
        wf, mf = f(warn), f(mine)
        obs = torch.stack((
            s[:, 2] * FT / 5000, torch.sin(s[:, 3]), torch.cos(s[:, 3]), torch.sin(s[:, 4]), torch.cos(s[:, 4]),
            s[:, 6] * FT / MACH, vel[:, 2] / MACH, torch.sin(s[:, 7]),
            f(self.ammo - self.used) / M, f(self._can_launch()),
            f(self.alive[e]), torch.sin(off), torch.cos(off), torch.sin(aspect), torch.cos(aspect),
            rng / 50000, closing / MACH, rel[:, 2] / 5000, s[e, 6] * FT / MACH,
            f(self.lock), f(self.lock[e]),
            wf, wf * torch.sin(w_off), wf * torch.cos(w_off), wf * torch.nan_to_num(w_rng, posinf=0.0) / 20000,
            wf * w_closing / 1000, wf * w_rel[:, 2] / 5000, wf * f(self.seeker[w]),
            mf, mf * torch.nan_to_num(o_rng, posinf=0.0) / 20000, mf * f(self.seeker[o]),
            1 - self.t.repeat_interleave(2) / self.config.max_time), dim=-1)
        if self.prev_obs:
            # the options chosen at the last decision: heading offset as sin, cos; climb angle (unit 20 deg); speed
            # (unit 340 m/s); all 0 before the first decision of a fight
            a, on = self.action, f(self.has_prev)
            off = self.heading_offsets[a[:, 0]]
            prev = torch.stack((on * torch.sin(off), on * torch.cos(off), on * self.climb_angles[a[:, 1]] / math.radians(20),
                                on * self.speeds[a[:, 2]] * FT / MACH), -1)
            obs = torch.cat((obs, prev), -1)
        return obs

    # ------------------------------------------------------------------ recording fight 0
    def _record(self):
        """One frame (every control interval, 0.2 s) of the fights in self.record_envs (default: fight 0). Rows are
        the recorded fights' aircraft in order (red, blue, red, blue, ...), missile slots likewise (M per aircraft)."""
        ms, M = self.missiles, self.M
        envs = torch.as_tensor(getattr(self, 'record_envs', [0]), device=self.device)
        rows = torch.stack((2 * envs, 2 * envs + 1), -1).reshape(-1)
        slots = (rows[:, None] * M + torch.arange(M, device=self.device)).reshape(-1)
        s = self.model.s[rows]
        c = lambda x: x.detach().cpu().numpy()
        self.trace.append(dict(
            t=(len(self.trace) + 1) * self.ctrl_steps * self.dt,
            pos=c(self._pos_si()[rows]), att=c(s[:, 3:6]), vt=c(s[:, 6]), aoa=c(s[:, 7]), alt_ft=c(s[:, 2]),
            ned_ft=c(s[:, :2]), alive=c(self.alive[rows]), lock=c(self.lock[rows]),
            m_pos=c(ms.pos[slots]), m_status=c(ms.status[slots]), m_seeker=c(self.seeker[slots]),
            m_speed=c(ms.vel[slots].norm(dim=-1)), action=c(self.action[rows]), used=c(self.used[rows]),
            fight_t=c(self.t[envs])))
