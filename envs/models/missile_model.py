import math
import torch

G = 9.81

# Exact port of LAG's MissileSimulator (envs/JSBSim/core/simulatior.py), a short-range AIM-9L.
# Kept so the port can be checked against LAG step by step, and for sim-to-sim transfer to LAG.
AIM9L_LAG = dict(
    t_max=60.0,         # s, missile life
    t_thrust=3.0,       # s, motor burn time
    thrust=120.0 * G * 6.0,  # N, LAG: g * Isp(120 s) * dm
    dm=6.0,             # kg/s, propellant flow while burning
    m0=84.0,            # kg, launch mass
    length=2.87,        # m
    diameter=0.127,     # m
    drag='lag',         # constant cD, frontal area grows with turn rate
    cd=0.4,
    rho='exp',          # 1.225 * exp(-h / 9300)
    K=3.0,              # proportional-navigation constant
    K_decay=True,       # K shrinks linearly to 0 at t_max
    n_max=30.0,         # g, load-factor limit per axis
    Rc=300.0,           # m, kill radius, checked once per step
    cpa=False,
    v_min=150.0,        # m/s, slower than this = miss (checked from launch)
    mach_min=None,
    lost_time=5.0,      # s of continuously growing range = miss
)

# Medium-range AIM-120C-class missile. Real performance data is not public; mass, size, motor and the
# zero-lift drag curve follow the open-source BVR Sim model (github.com/lizi-Margin/bvr_sim, GPL-3.0),
# which gives a top speed near Mach 4. cn_alpha, alpha_max, n_max and Rc are assumptions.
AIM120C = dict(
    t_max=120.0,
    t_thrust=8.0,
    thrust=16325.0,     # N (Isp about 260 s with dm below)
    dm=6.41,            # kg/s (51 kg of propellant in 8 s)
    m0=161.48,          # kg
    length=3.65,
    diameter=0.178,
    drag='mach',        # zero-lift drag from a Mach table + drag due to lift
    # zero-lift drag coefficient at Mach 0, 0.2, ..., 5.0, referenced to the body cross-section
    cd0_table=[0.489, 0.489, 0.489, 0.489, 0.500, 0.889, 0.788, 0.760, 0.710, 0.653, 0.602, 0.557, 0.518,
               0.483, 0.452, 0.425, 0.402, 0.381, 0.363, 0.347, 0.333, 0.321, 0.310, 0.300, 0.292, 0.286],
    cn_alpha=15.0,      # 1/rad, normal-force slope: normal force = q * S * cn_alpha * alpha
    alpha_max=math.radians(25.0),  # largest usable angle of attack; limits g at low dynamic pressure
    rho='isa',
    K=3.0,
    K_decay=False,
    n_max=30.0,         # g, structural/autopilot limit on the total load factor
    Rc=20.0,            # m, kill radius, checked at the closest point of approach inside each step
    cpa=True,
    v_min=None,
    mach_min=0.8,       # slower than this after burnout = miss
    lost_time=5.0,
)


def isa_atmosphere(alt):
    """International Standard Atmosphere up to 20 km. alt in m; returns density (kg/m^3), speed of sound (m/s)."""
    alt = alt.clamp(0.0, 20000.0)
    temp = (288.15 - 0.0065 * alt).clamp(min=216.65)
    rho_tropo = 1.225 * (temp / 288.15) ** 4.25588
    rho_strato = 0.36392 * torch.exp((11000.0 - alt) / 6341.62)
    rho = torch.where(alt <= 11000.0, rho_tropo, rho_strato)
    return rho, torch.sqrt(1.4 * 287.05 * temp)


class MissileModel:
    """
    n point-mass missiles simulated together on the GPU, each chasing its own target with proportional
    navigation. Same equations as LAG's MissileSimulator; AIM9L_LAG reproduces it exactly.

    SI units (m, kg, s). Positions and velocities are (north, east, up). NeuralPlane's aircraft state is
    in feet, so the caller converts (x 0.3048) before launch() and step().

    The missile steers on whatever target position/velocity the caller passes to step(), so a sensor
    model (radar lock, datalink loss, seeker range) can later feed it a last-known or estimated target.
    """

    INACTIVE, LAUNCHED, HIT, MISS = -1, 0, 1, 2
    # why a missile stopped
    R_NONE, R_HIT, R_TIMEOUT, R_SLOW, R_RECEDING, R_TARGET_DEAD, R_GROUND = 0, 1, 2, 3, 4, 5, 6

    def __init__(self, n, device, dt, params=AIM120C, dtype=torch.float32):
        self.n = n
        self.device = torch.device(device)
        self.dt = dt
        self.p = dict(params)
        self.dtype = dtype
        self.S0 = math.pi * (self.p['diameter'] / 2) ** 2
        self.lost_steps = int(self.p['lost_time'] / dt)
        if self.p['drag'] == 'mach':
            self.cd0_table = torch.tensor(self.p['cd0_table'], device=self.device, dtype=dtype)

        z = lambda *shape: torch.zeros(shape, device=self.device, dtype=dtype)
        self.pos, self.vel = z(n, 3), z(n, 3)
        self.theta, self.phi = z(n), z(n)        # flight-path pitch and heading (from north toward east), rad
        self.dtheta, self.dphi = z(n), z(n)      # their rates at the previous step
        self.mass = z(n)
        self.t = torch.zeros(n, device=self.device, dtype=torch.float64)  # float64 so the burn ends on the same step in any precision
        self.dist_prev = torch.full((n,), float('inf'), device=self.device, dtype=dtype)
        self.min_dist = torch.full((n,), float('inf'), device=self.device, dtype=dtype)  # closest approach so far
        self.inc_count = torch.zeros(n, dtype=torch.long, device=self.device)
        self.status = torch.full((n,), self.INACTIVE, dtype=torch.long, device=self.device)
        self.end_reason = torch.zeros(n, dtype=torch.long, device=self.device)

    @property
    def is_alive(self):
        return self.status == self.LAUNCHED

    def reset(self, mask):
        """Put the masked missiles back on the rail."""
        self.status[mask] = self.INACTIVE
        self.end_reason[mask] = self.R_NONE

    def launch(self, mask, pos, vel, pitch, heading):
        """
        Launch the masked missiles. pos, vel (n, 3) and pitch, heading (n,) are the launching aircraft's;
        as in LAG, the missile takes the aircraft's speed and points along its pitch and heading.
        """
        self.pos[mask], self.vel[mask] = pos[mask].to(self.dtype), vel[mask].to(self.dtype)
        self.theta[mask], self.phi[mask] = pitch[mask].to(self.dtype), heading[mask].to(self.dtype)
        self.dtheta[mask], self.dphi[mask] = 0.0, 0.0
        self.mass[mask], self.t[mask] = self.p['m0'], 0.0
        self.dist_prev[mask], self.min_dist[mask] = float('inf'), float('inf')
        self.inc_count[mask] = 0
        self.status[mask] = self.LAUNCHED
        self.end_reason[mask] = self.R_NONE

    def _cd0(self, mach):
        x = (mach / 0.2).clamp(0.0, len(self.p['cd0_table']) - 1 - 1e-4)
        i = x.long()
        return torch.lerp(self.cd0_table[i], self.cd0_table[i + 1], x - i)

    def step(self, tgt_pos, tgt_vel, tgt_alive=None, guide_pos=None, guide_vel=None):
        """
        Advance every flying missile by dt. tgt_pos, tgt_vel: (n, 3), where each missile's target really is,
        used to decide hit or miss; tgt_alive: (n,) bool. guide_pos, guide_vel: where the missile believes the
        target is, used for steering (default: the truth). Returns the mask of missiles that hit on this step.
        """
        p, dt = self.p, self.dt
        fly = self.is_alive
        if tgt_alive is None:
            tgt_alive = torch.ones(self.n, dtype=torch.bool, device=self.device)
        self.t = self.t + dt * fly.double()
        powered = self.t < p['t_thrust']

        # proportional navigation: turn at K times the rotation rate of the line of sight
        true_r = tgt_pos.to(self.dtype) - self.pos
        true_w = tgt_vel.to(self.dtype) - self.vel
        r = true_r if guide_pos is None else guide_pos.to(self.dtype) - self.pos
        w = true_w if guide_vel is None else guide_vel.to(self.dtype) - self.vel
        v = self.vel.norm(dim=-1).clamp(min=1e-6)
        Rxy2 = (r[:, 0] ** 2 + r[:, 1] ** 2).clamp(min=1e-6)
        Rxy = Rxy2.sqrt()
        R2 = Rxy2 + r[:, 2] ** 2
        dist = true_r.norm(dim=-1) if guide_pos is not None else R2.sqrt()
        dbeta = (w[:, 1] * r[:, 0] - w[:, 0] * r[:, 1]) / Rxy2                                   # azimuth rate
        deps = (w[:, 2] * Rxy2 - r[:, 2] * (r[:, 0] * w[:, 0] + r[:, 1] * w[:, 1])) / (R2 * Rxy)  # elevation rate
        cos_path = torch.cos(torch.asin((self.vel[:, 2] / v).clamp(-1.0, 1.0)))
        K = p['K'] * ((p['t_max'] - self.t) / p['t_max']).clamp(min=0.0).to(self.dtype) if p['K_decay'] else p['K']
        ny = (K * v / G * cos_path * dbeta).clamp(-p['n_max'], p['n_max'])        # horizontal load factor, g
        nz = (K * v / G * deps + cos_path).clamp(-p['n_max'], p['n_max'])         # vertical, 1 g holds level

        # hit / miss
        if p['cpa']:
            t_ca = (-(true_r * true_w).sum(-1) / (true_w * true_w).sum(-1).clamp(min=1e-9)).clamp(0.0, dt)
            near = (true_r + true_w * t_ca[:, None]).norm(dim=-1)
        else:
            near = dist
        self.min_dist = torch.where(fly, torch.minimum(self.min_dist, near), self.min_dist)
        growing = fly & (dist > self.dist_prev)
        self.inc_count = torch.where(growing, self.inc_count + 1, torch.zeros_like(self.inc_count))
        self.dist_prev = torch.where(fly, dist, self.dist_prev)

        hit = fly & (near < p['Rc']) & tgt_alive
        if p['v_min'] is not None:
            slow = v < p['v_min']
        else:
            slow = ~powered & (v < p['mach_min'] * isa_atmosphere(self.pos[:, 2])[1])
        reason = torch.full_like(self.end_reason, self.R_NONE)
        for cond, code in ((self.pos[:, 2] < 0, self.R_GROUND), (~tgt_alive, self.R_TARGET_DEAD),
                           (self.inc_count >= self.lost_steps, self.R_RECEDING), (slow, self.R_SLOW),
                           (self.t > p['t_max'], self.R_TIMEOUT)):
            reason = torch.where(cond, torch.full_like(reason, code), reason)
        miss = fly & ~hit & (reason != self.R_NONE)
        move = fly & ~hit & ~miss

        # point-mass dynamics
        pos = self.pos + dt * self.vel
        alt = pos[:, 2]
        weight = self.mass * G
        thrust = p['thrust'] * powered.to(self.dtype)
        if p['drag'] == 'lag':
            rho = 1.225 * torch.exp(-alt / 9300.0)
            area = self.S0 + torch.sqrt(torch.sin(self.dtheta) ** 2 + torch.sin(self.dphi) ** 2) * p['diameter'] * p['length']
            drag = 0.5 * p['cd'] * area * rho * v ** 2
        else:
            rho, sound = isa_atmosphere(alt)
            lift_per_rad = (0.5 * rho * v ** 2 * self.S0 * p['cn_alpha']).clamp(min=1e-3)  # normal force per rad of AoA
            # the fins can only hold alpha_max, so thin air or low speed caps the available g
            n_cmd = torch.sqrt(ny ** 2 + nz ** 2).clamp(min=1e-6)
            n_avail = torch.minimum(lift_per_rad * p['alpha_max'] / weight, torch.full_like(n_cmd, p['n_max']))
            scale = (n_avail / n_cmd).clamp(max=1.0)
            ny, nz = ny * scale, nz * scale
            normal_force = weight * n_cmd * scale
            # zero-lift drag + drag due to lift (normal force tilted back by the angle of attack)
            drag = 0.5 * rho * v ** 2 * self.S0 * self._cd0(v / sound) + normal_force ** 2 / lift_per_rad
        nx = (thrust - drag) / weight
        cos_t = torch.cos(self.theta)
        dv = G * (nx - torch.sin(self.theta))
        dphi = G / v * (ny / cos_t)
        dtheta = G / v * (nz - cos_t)
        v_new = v + dt * dv
        phi = self.phi + dt * dphi
        theta = self.theta + dt * dtheta
        vel = torch.stack((v_new * torch.cos(theta) * torch.cos(phi),
                           v_new * torch.cos(theta) * torch.sin(phi),
                           v_new * torch.sin(theta)), dim=-1)

        self.pos = torch.where(move[:, None], pos, self.pos)
        self.vel = torch.where(move[:, None], vel, self.vel)
        self.theta, self.phi = torch.where(move, theta, self.theta), torch.where(move, phi, self.phi)
        self.dtheta, self.dphi = torch.where(move, dtheta, self.dtheta), torch.where(move, dphi, self.dphi)
        self.mass = torch.where(move & powered, self.mass - dt * p['dm'], self.mass)
        self.status = torch.where(hit, torch.full_like(self.status, self.HIT), self.status)
        self.status = torch.where(miss, torch.full_like(self.status, self.MISS), self.status)
        self.end_reason = torch.where(hit, torch.full_like(reason, self.R_HIT), self.end_reason)
        self.end_reason = torch.where(miss, reason, self.end_reason)
        return hit
