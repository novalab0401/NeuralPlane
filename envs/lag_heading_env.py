"""
LAG's HeadingTask on the GPU: num_envs F-16s (the lag_f16 port of LAG's JSBSim F-16, envs/models/lag_f16.py), each
flying LAG's SingleControlEnv('1/heading') episode. Track T1 of renders/lag_transfer/EXPERIMENT_PLAN.md: a policy
trained here is run unchanged in LAG.

Reproduced from LAG (envs/JSBSim/envs/singlecontrol_env.py, env_base.py, tasks/heading_task.py, core/catalog.py,
termination_conditions/*, reward_functions/heading_reward.py, altitude_reward.py), line by line, in float64:
- start: heading U(0, 180) deg, altitude U(14000, 30000) ft, body-x speed U(400, 1200) ft/s (drawn in that order) at
  60 N 120 E, level, gear up after RunIC (LAG's AircraftSimulator.reload); the targets are the start values.
- action: MultiDiscrete [41, 41, 41, 30] -> aileron, elevator, rudder in [-1, 1], throttle in [0.4, 0.9], written to
  fcs/*-cmd-norm (the F-16's own fly-by-wire flies them; fbw-override stays 0) and held for 12 JSBSim runs (0.2 s).
- observation (12): delta altitude (km), delta heading (rad), delta body-x speed (mh), altitude (5 km), roll and
  pitch sin / cos, body velocities (mh), calibrated airspeed (mh); clipped to [-10, 10]. LAG's property bounds are
  applied where LAG applies them (on every property write: delta heading +-180, speeds +-700 m/s, ...).
- after the 12 runs: observation, then termination (UnreachHeading, which also draws the next target, ExtremeState,
  Overload, LowAltitude, Timeout, in LAG's order, stopping at the first that ends the episode), then reward
  (HeadingReward + AltitudeReward, so a target changed in this step already counts).
- an ended episode restarts at once; the observation returned with done is the first of the next episode.

Random draws: config rng 'torch' (training: one CPU torch.Generator for all envs) or 'numpy' (one numpy Generator per
env, seeded as LAG seeds an env, gymnasium seeding.np_random(seed + i): with the same seeds and the same flights, the
same starts and targets as LAG; for side-by-side runs, slow).
"""
import math

import gym
import numpy as np
import torch

from .models.lag_f16 import LAGF16
from .utils.utils import parse_config

FT = 0.3048
RADTODEG = 57.29577951308232           # JSBSim's radtodeg
INCREMENT = [0.2, 0.4, 0.6, 0.8, 1.0] + [1.0] * 10
CAUSES = ('unreached heading', 'extreme state', 'overload', 'low altitude', 'timeout')
WGS_A, WGS_B = 6378137.0, 6356752.31424518      # pymap3d's WGS84 (m)


def _pymod(a, b):
    """Python's float a % b (exact, the sign of b), as LAG computes it; torch.remainder rounds differently."""
    m = torch.fmod(a, b)
    return torch.where((m != 0) & ((m < 0) != (b < 0)), m + b, m)


def in_range_deg(angle):
    """LAG's in_range_deg: (-180, 180]."""
    angle = _pymod(angle, torch.full_like(angle, 360.0))
    return torch.where(angle > 180, angle - 360, angle)


class LAGHeadingEnv(gym.Env):
    def __init__(self, num_envs=1, config='lag_heading', random_seed=None, device='cuda:0', overrides=None):
        cfg = parse_config(config)
        for k, v in (overrides or {}).items():
            setattr(cfg, k, v)
        self.config = cfg
        self.device = torch.device(device)
        self.num_envs = self.n = num_envs
        self.num_agents, self.num_actions, self.num_observation = 1, 4, 12
        self.nvec = [41, 41, 41, 30]
        self.observation_space = gym.spaces.Box(low=-10.0, high=10.0, shape=(12,))
        self.action_space = gym.spaces.MultiDiscrete(self.nvec)
        self.sim = LAGF16(num_envs, device)
        self.dt = 1.0 / cfg.sim_freq
        self.seed_value = 0 if random_seed is None else int(random_seed)
        self.rng_mode = getattr(cfg, 'rng', 'torch')
        if self.rng_mode == 'numpy':
            from gymnasium.utils import seeding
            self.np_rngs = [seeding.np_random(self.seed_value + i)[0] for i in range(num_envs)]
        else:
            self.gen = torch.Generator().manual_seed(self.seed_value)
        z = lambda dtype=torch.float64: torch.zeros(num_envs, dtype=dtype, device=self.device)
        self.target_heading, self.target_alt_ft, self.target_u_mps = z(), z(), z()
        self.check_time, self.sim_time = z(), z()
        self.turns, self.steps = z(torch.long), z(torch.long)
        self.ep_reward = z()
        self.cause = z(torch.long)
        lon0, lat0, alt0 = cfg.battle_field_center
        self.origin = (math.radians(lat0), math.radians(lon0), float(alt0))
        self.stats = {}

    # ------------------------------------------------------------------ random draws (LAG's np_random.uniform)
    def _uniform(self, mask, lo, hi):
        """One uniform draw in [lo, hi) per env in mask (k,), float64 on the device."""
        idx = mask.nonzero().squeeze(-1).tolist()
        if self.rng_mode == 'numpy':
            vals = [self.np_rngs[i].uniform(lo, hi) for i in idx]
            return torch.tensor(vals, dtype=torch.float64, device=self.device)
        r = torch.rand(len(idx), generator=self.gen, dtype=torch.float64).to(self.device)
        return lo + (hi - lo) * r

    def _uniform_pm(self, mask, delta):
        """np_random.uniform(-delta, delta) per env in mask, delta (k,) differing per env."""
        idx = mask.nonzero().squeeze(-1).tolist()
        if self.rng_mode == 'numpy':
            d = delta.tolist()
            vals = [self.np_rngs[i].uniform(-dj, dj) for i, dj in zip(idx, d)]
            return torch.tensor(vals, dtype=torch.float64, device=self.device)
        r = torch.rand(len(idx), generator=self.gen, dtype=torch.float64).to(self.device)
        return -delta + (2 * delta) * r

    # ------------------------------------------------------------------ episode start
    def _reset(self, mask):
        if not bool(mask.any()):
            return
        cfg = self.config
        heading = self._uniform(mask, *cfg.init_heading_deg)
        alt = self._uniform(mask, *cfg.init_altitude_ft)
        u = self._uniform(mask, *cfg.init_u_fps)
        heading = heading.clamp(0.0, 360.0)                      # ic/psi-true-deg bounds
        alt = alt.clamp(-1400.0, 85000.0)                        # ic/h-sl-ft bounds
        k = len(heading)
        lat = torch.full((k,), math.radians(cfg.init_lat_deg), dtype=torch.float64, device=self.device)
        lon = torch.full((k,), math.radians(cfg.init_lon_deg), dtype=torch.float64, device=self.device)
        zero = torch.zeros(k, dtype=torch.float64, device=self.device)
        self.sim.reset(mask, lat, lon, alt, zero, zero, heading * (math.pi / 180.0), u, zero, zero, zero, zero, zero)
        idx = mask.nonzero().squeeze(-1)
        self.target_heading[idx] = heading.clamp(0.0, 360.0)
        self.target_alt_ft[idx] = alt.clamp(-1400.0, 85000.0)
        self.target_u_mps[idx] = (u * FT).clamp(-700.0, 700.0)
        self.check_time[idx] = 0.0
        self.sim_time[idx] = 0.0
        self.turns[idx] = 0
        self.steps[idx] = 0
        self.ep_reward[idx] = 0.0

    def reset(self):
        self._reset(torch.ones(self.n, dtype=torch.bool, device=self.device))
        self.stats = {}
        self.obs64 = self._obs()
        return self.obs64.float()

    # ------------------------------------------------------------------ LAG's properties, as LAG reads them
    def _props(self):
        sim, b = self.sim, self.sim.bus
        L = sim.loc
        h_ft = L['alt']
        psi_deg = b.get('attitude/psi-rad') * RADTODEG
        u_mps = (sim.uvw[:, 0] * FT).clamp(-700.0, 700.0)
        return dict(
            h_ft=h_ft,
            h_m=(h_ft * FT).clamp(-500.0, 26000.0),
            delta_alt=((self.target_alt_ft - h_ft) * FT).clamp(-40000.0, 40000.0),
            delta_heading=in_range_deg(self.target_heading - psi_deg).clamp(-180.0, 180.0),
            delta_u=(self.target_u_mps - u_mps).clamp(-1400.0, 1400.0),
            roll=b.get('attitude/roll-rad'), pitch=b.get('attitude/pitch-rad'),
            u_mps=u_mps, v_mps=(sim.uvw[:, 1] * FT).clamp(-700.0, 700.0), w_mps=(sim.uvw[:, 2] * FT).clamp(-700.0, 700.0),
            vc_mps=(b.get('velocities/vc-fps') * FT).clamp(0.0, 1400.0),
            v_down_mps=(sim.vel_ned[:, 2] * FT).clamp(-700.0, 700.0),
            lat=L['lat'], lon=L['lon'])

    def _obs(self, p=None):
        """LAG's HeadingTask.get_obs, float64 (n, 12)."""
        p = self._props() if p is None else p
        obs = torch.stack((
            p['delta_alt'] / 1000, p['delta_heading'] / 180 * math.pi, p['delta_u'] / 340, p['h_m'] / 5000,
            torch.sin(p['roll']), torch.cos(p['roll']), torch.sin(p['pitch']), torch.cos(p['pitch']),
            p['u_mps'] / 340, p['v_mps'] / 340, p['w_mps'] / 340, p['vc_mps'] / 340), -1)
        return obs.clamp(-10.0, 10.0)

    def _up_m(self, p):
        """LAG's get_position()[2]: pymap3d.geodetic2ned(lat, lon, h_m, 60, 120, 0) up component."""
        lat0, lon0, alt0 = self.origin
        e2 = 1.0 - (WGS_B / WGS_A) ** 2

        def ecef(lat, lon, h):
            N = WGS_A / torch.sqrt(1.0 - e2 * torch.sin(lat) ** 2)
            return ((N + h) * torch.cos(lat) * torch.cos(lon), (N + h) * torch.cos(lat) * torch.sin(lon),
                    (N * (WGS_B / WGS_A) ** 2 + h) * torch.sin(lat))

        x, y, z = ecef(p['lat'], p['lon'], p['h_m'])
        t = torch.full_like(p['lat'], lat0), torch.full_like(p['lat'], lon0), torch.full_like(p['lat'], alt0)
        x0, y0, z0 = ecef(*t)
        dx, dy, dz = x - x0, y - y0, z - z0
        return math.cos(lat0) * math.cos(lon0) * dx + math.cos(lat0) * math.sin(lon0) * dy + math.sin(lat0) * dz

    # ------------------------------------------------------------------ one decision
    @torch.no_grad()
    def step(self, action):
        cfg = self.config
        a = action.to(self.device).double()
        cmd = torch.stack((a[:, 0] * 2.0 / (self.nvec[0] - 1.0) - 1.0, a[:, 1] * 2.0 / (self.nvec[1] - 1.0) - 1.0,
                           a[:, 2] * 2.0 / (self.nvec[2] - 1.0) - 1.0, a[:, 3] * 0.5 / (self.nvec[3] - 1.0) + 0.4), -1)
        bus = self.sim.bus
        bus['fcs/aileron-cmd-norm'] = cmd[:, 0].clamp(-1.0, 1.0)
        bus['fcs/elevator-cmd-norm'] = cmd[:, 1].clamp(-1.0, 1.0)
        bus['fcs/rudder-cmd-norm'] = cmd[:, 2].clamp(-1.0, 1.0)
        bus['fcs/throttle-cmd-norm'] = cmd[:, 3].clamp(0.0, 0.9)
        self.steps += 1
        for _ in range(cfg.agent_interaction_steps):
            self.sim.step()
            self.sim_time = self.sim_time + self.dt
        p = self._props()
        obs = self._obs(p)

        # termination, in LAG's order; the first condition that ends the episode stops the rest
        done = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        cause = torch.zeros(self.n, dtype=torch.long, device=self.device)
        check = self.sim_time >= self.check_time
        missed = check & (p['delta_heading'].abs() > 10)
        done |= missed
        cause[missed] = 1
        reached = check & ~missed
        if bool(reached.any()):
            idx = reached.nonzero().squeeze(-1)
            delta = torch.tensor(INCREMENT, dtype=torch.float64, device=self.device)[self.turns[idx]]
            dh = self._uniform_pm(reached, delta * cfg.max_heading_increment)
            da = self._uniform_pm(reached, delta * cfg.max_altitude_increment)
            du = self._uniform_pm(reached, delta * cfg.max_velocities_u_increment)
            hd = _pymod(self.target_heading[idx] + dh + 360, torch.full_like(dh, 360.0))
            self.target_heading[idx] = hd.clamp(0.0, 360.0)
            self.target_alt_ft[idx] = torch.clamp(self.target_alt_ft[idx] + da, min=15000.0).clamp(-1400.0, 85000.0)
            self.target_u_mps[idx] = torch.clamp(self.target_u_mps[idx] + du, min=120.0).clamp(-700.0, 700.0)
            self.check_time[idx] = (self.check_time[idx] + cfg.check_interval).clamp(0.0, 1e6)
            self.turns[idx] += 1
        b = self.sim.bus
        nx, ny, nz = b.get('accelerations/n-pilot-x-norm'), b.get('accelerations/n-pilot-y-norm'), b.get('accelerations/n-pilot-z-norm')
        extreme = ((self.sim.v_i.norm(dim=-1) >= 1e10) | (self.sim.pqr.norm(dim=-1) >= 1000) | (p['h_ft'] >= 1e10)
                   | (torch.stack((nx.abs(), ny.abs(), nz.abs()), -1).amax(-1) > 10.0))
        over = (self.sim_time > 10) & ((nx.abs() > cfg.acceleration_limit_x) | (ny.abs() > cfg.acceleration_limit_y)
                                       | ((nz + 1).abs() > cfg.acceleration_limit_z))
        low = p['h_m'] <= cfg.altitude_limit
        timeout = self.steps >= cfg.max_steps
        for c, cond in enumerate((extreme, over, low, timeout), start=2):
            new = cond & ~done
            cause[new] = c
            done |= new

        # reward, with this step's targets (a new target drawn above already counts)
        p = self._props()
        heading_r = torch.exp(-((p['delta_heading'] / 5.0) ** 2))
        alt_r = torch.exp(-((p['delta_alt'] / 15.24) ** 2))
        roll_r = torch.exp(-((p['roll'] / 0.35) ** 2))
        speed_r = torch.exp(-((p['delta_u'] / 24) ** 2))
        reward = (heading_r * alt_r * roll_r * speed_r) ** (1 / 4)
        ego_z = self._up_m(p) / 1000
        ego_vz = -p['v_down_mps'] / 340
        safe, danger, kv = cfg.AltitudeReward_safe_altitude, cfg.AltitudeReward_danger_altitude, cfg.AltitudeReward_Kv
        Pv = torch.where(ego_z <= safe, -torch.clamp(ego_vz / kv * (safe - ego_z) / safe, 0.0, 1.0), torch.zeros_like(ego_z))
        PH = torch.where(ego_z <= danger, torch.clamp(ego_z / danger, 0.0, 1.0) - 1.0 - 1.0, torch.zeros_like(ego_z))
        reward = reward + Pv + PH
        self.ep_reward += reward

        if bool(done.any()):
            self._count('episodes', done.sum())
            self._count('decisions', self.steps[done].sum())
            self._count('targets reached', self.turns[done].sum())
            self._count('return', self.ep_reward[done].sum())
            for c, name in enumerate(CAUSES, start=1):
                self._count(name, (cause[done] == c).sum())
        self.cause = cause
        self._reset(done)
        if bool(done.any()):
            obs = torch.where(done[:, None], self._obs(), obs)
        self.obs64 = obs                    # float64, what the policy gets (as float32)
        zeros = torch.zeros_like(done)
        return obs.float(), reward.float(), done, zeros, zeros, {}

    def _count(self, key, value):
        self.stats[key] = self.stats.get(key, 0.0) + float(value)

    def pop_stats(self):
        s, self.stats = self.stats, {}
        eps = s.pop('episodes', 0)
        if not eps:
            return {}
        out = {f'heading/{k}': v / eps for k, v in s.items() if k in CAUSES}
        out.update({'heading/episode length (s)': s.get('decisions', 0) * 0.2 / eps,
                    'heading/targets reached': s.get('targets reached', 0) / eps,
                    'heading/return': s.get('return', 0) / eps, 'heading/episodes': eps})
        return out
