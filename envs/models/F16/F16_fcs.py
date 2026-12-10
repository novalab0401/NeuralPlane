import math
import torch

G = 32.174  # ft/s^2

# Gains are for a dynamic pressure of Q_REF and are scaled by Q_REF / qbar, because a surface's effect grows with
# dynamic pressure. Values were tuned on step responses over the model's envelope (renders/fcs/scripts/step_response.py).
Q_REF = 300.0  # psf (about 700 ft/s at 22,000 ft)
DEFAULT_PARAMS = dict(
    # inner loops (stick -> surfaces)
    kp_n=4.0,            # elevator deg per g of load-factor error
    ki_n=8.0,            # elevator deg per g-second
    kq=0.8,              # elevator deg per deg/s of pitch rate (damping)
    n_max=9.0,           # g limits of the command, as in JSBSim's F-16 (+9 / -4 g; -3 here, the airframe limit used so far)
    n_min=-3.0,
    # AoA limiter. The real flight control computer limits at about 25 deg; this model, whose leading-edge flap is
    # fixed at 0, departs in sideslip when pulled and rolled at 25 deg in thin air, and not at 20.
    alpha_limit_deg=20.0,
    alpha_min_deg=-5.0,       # and the same on the negative side (the aero model ends at -20 deg)
    k_alpha=0.3,         # g of command taken away per deg of AoA beyond the limit
    kp_p=0.25,           # aileron deg per deg/s of roll-rate error
    ki_p=0.4,            # aileron deg per deg of accumulated roll-rate error
    p_max_deg=180.0,     # largest commanded roll rate
    # roll-rate command limit from a measured table (path relative to envs/), times roll_margin: the roll authority of
    # LAG's JSBSim F-16, so both aircraft roll alike (renders/lag_transfer/scripts/roll_check.py). None: p_max_deg only.
    roll_limit='models/F16/lag_match/roll_limit.json',
    roll_margin=0.85,
    p_tau=0.35,          # s, first-order command model on the roll-rate command, slow enough for both aircraft to follow
    n_tau=0.25,          # s, the same on the g command. With the g-loop gains above, chosen so both aircraft follow g
                         # steps most alike (renders/lag_transfer/scripts/pitch_check.py; a sweep of 24 settings)
    # roll authority is cut at high AoA (full below alpha_limit - roll_fade_deg, a fifth of it at the limit), as the
    # real flight control computer does: there the ailerons mostly yaw the aircraft, and it departs in sideslip
    roll_fade_deg=12.0,
    k_beta=2.5,          # rudder deg per deg of sideslip
    kr=0.5,              # rudder deg per deg/s of yaw rate beyond the coordinated-turn value
    # outer loops (heading, climb angle, speed -> stick)
    k_heading=0.5,       # commanded turn rate (rad/s) per rad of heading error
    bank_max_deg=75.0,
    # autopilot turns bank no further than the g available at this AoA allows, estimated from the measured lift per
    # degree (zero-lift AoA about -1 deg). Past it the turn bleeds energy fast, and NeuralPlane's and LAG's F-16, alike
    # below it, part ways at the AoA limit (renders/lag_transfer: sustained turns at 25-32k ft).
    alpha_turn_deg=16.0,
    k_bank=2.5,          # commanded roll rate (rad/s) per rad of bank error
    k_climb=0.6,         # commanded climb-angle rate (rad/s) per rad of climb-angle error
    kp_v=0.02,           # throttle (0..1) per ft/s of speed error
    ki_v=0.004,          # throttle per ft of accumulated speed error
    n_push=0.0,          # the autopilot never pushes below this g (it unloads to descend, it doesn't bunt)
    # speed protection. Below v_protect the bank limit and the climb command are reduced, so the aircraft can't be
    # turned or pulled below the model's 300 ft/s limit. Above v_fast the nose is raised, so a dive can't run past
    # its 900 ft/s limit (the model has no speedbrake, and idle thrust is still 1000 lb).
    v_protect=450.0,
    v_floor=350.0,
    v_fast=820.0,
    v_max=860.0,
    # robustness options (2026-12-07, renders/lag_transfer/robust/); the defaults keep the behaviour the BVR policies
    # up to bvr_dodge/49 were trained with.
    # measure_float64: read the aircraft state in float64 (model.s64, which LAGF16Model and JSBSimF16Model keep) and
    # compute the controls in float64. With the float32 state, the load factor measured by differencing velocity over
    # one 1/60 s step carries about 1e-4 g of rounding noise, straight into the elevator, and two simulations whose
    # float64 states differ in the last bits round differently: a seed the closed loop then amplifies.
    measure_float64=False,
    # nz_tau: s, first-order filter on the measured load factors (0 = none), against the same differencing noise
    nz_tau=0.0,
)


class F16FlightControl:
    """
    A classical flight controller for the F-16 model, n aircraft at once, in two layers like the real aircraft
    and like the JSBSim F-16 that LAG and BVR Gym fly:

    - inner (fly-by-wire) layer: takes a load-factor command (g) and a roll-rate command, as from the stick, and
      moves elevator, aileron and rudder. It holds the commanded g with a PI loop plus pitch-rate damping,
      limits g and angle of attack, holds the commanded roll rate, and keeps the turn coordinated (sideslip to
      zero, yaw damper). Structure follows the pitch, roll and yaw channels of JSBSim's aircraft/f16/f16.xml.
    - outer (autopilot) layer: holds a heading, a climb angle and a speed by commanding bank, g and throttle,
      the job BVR Gym's PID autopilot does.

    action() returns the aircraft model's normalised controls [thrust, elevator, aileron, rudder] in [-1, 1].
    Call it once per simulation step; it measures load factor from the change in velocity since its last call.
    """

    def __init__(self, n, device, dt, params=None):
        self.n, self.device, self.dt = n, torch.device(device), dt
        self.p = {**DEFAULT_PARAMS, **(params or {})}
        z = lambda *shape: torch.zeros(shape, device=self.device)
        self.int_n, self.int_p, self.int_v = z(n), z(n), z(n)     # integrators, in surface deg / throttle units
        self.p_model = z(n)                                        # roll-rate command after the command model, deg/s
        self.n_model = torch.ones(n, device=self.device)           # g command after the command model
        self.turn_side = z(n)                                      # +1 right / -1 left while reversing, else 0
        self.prev_vel = z(n, 3)
        self.fresh = torch.ones(n, dtype=torch.bool, device=self.device)
        self.nz, self.ny = torch.ones(n, device=self.device), z(n)
        self.n_cmd, self.p_cmd, self.bank_cmd = z(n), z(n), z(n)  # last commands, for plots
        self.roll_table = None
        if self.p['roll_limit']:
            import json, os
            path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))), self.p['roll_limit'])
            with open(path) as f:
                t = json.load(f)
            self.roll_table = {k: torch.tensor(t[k], dtype=torch.float32, device=self.device) for k in ('alt', 'speed', 'p_max')}

    def reset(self, mask):
        self.int_n[mask], self.int_p[mask], self.int_v[mask], self.turn_side[mask] = 0.0, 0.0, 0.0, 0.0
        self.p_model[mask] = 0.0
        self.n_model[mask] = 1.0
        self.fresh[mask] = True

    # ------------------------------------------------------------------ measurements
    def _state(self, model):
        """The state the controller works from: float64 (model.s64) if measure_float64 and the model keeps it."""
        if self.p['measure_float64'] and getattr(model, 's64', None) is not None:
            return model.s64
        return model.s

    @staticmethod
    def _velocity(s):
        """(north, east, up) velocity in ft/s."""
        sphi, cphi, sth, cth, spsi, cpsi = (f(s[:, i]) for i in (3, 4, 5) for f in (torch.sin, torch.cos))
        U = s[:, 6] * torch.cos(s[:, 7]) * torch.cos(s[:, 8])
        V = s[:, 6] * torch.sin(s[:, 8])
        W = s[:, 6] * torch.sin(s[:, 7]) * torch.cos(s[:, 8])
        return torch.stack((U * cth * cpsi + V * (sphi * cpsi * sth - cphi * spsi) + W * (cphi * sth * cpsi + sphi * spsi),
                            U * cth * spsi + V * (sphi * spsi * sth + cphi * cpsi) + W * (cphi * sth * spsi - sphi * cpsi),
                            U * sth - V * sphi * cth - W * cphi * cth), dim=-1)

    def _measure(self, s):
        """Load factors along the body axes (what accelerometers read), from the velocity change over the last step."""
        vel = self._velocity(s)
        prev = torch.where(self.fresh[:, None], vel, self.prev_vel)
        force = (vel - prev) / self.dt
        force[:, 2] += G
        sphi, cphi, sth, cth, spsi, cpsi = (f(s[:, i]) for i in (3, 4, 5) for f in (torch.sin, torch.cos))
        z_body = torch.stack((cphi * sth * cpsi + sphi * spsi, cphi * sth * spsi - sphi * cpsi, -cphi * cth), dim=-1)
        y_body = torch.stack((sphi * sth * cpsi - cphi * spsi, sphi * sth * spsi + cphi * cpsi, -sphi * cth), dim=-1)
        nz, ny = -(force * z_body).sum(-1) / G, (force * y_body).sum(-1) / G
        if self.p['nz_tau'] > 0:
            k = min(self.dt / self.p['nz_tau'], 1.0)
            fresh = self.fresh
            nz = torch.where(fresh, nz, self.nz + k * (nz - self.nz))
            ny = torch.where(fresh, ny, self.ny + k * (ny - self.ny))
        self.nz, self.ny = nz, ny
        self.prev_vel, self.fresh = vel, torch.zeros_like(self.fresh)
        return vel

    @staticmethod
    def _qbar(s):
        tfac = 1 - 0.703e-5 * s[:, 2]
        return 0.5 * 2.377e-3 * tfac ** 4.14 * s[:, 6] ** 2

    # ------------------------------------------------------------------ inner layer
    def surfaces(self, model, n_cmd, p_cmd, throttle):
        """n_cmd: load factor in g; p_cmd: roll rate in rad/s; throttle: 0..1. Returns the model's normalised controls."""
        p, s, dt = self.p, self._state(model), self.dt
        deg = 180.0 / math.pi
        gain = (Q_REF / self._qbar(s).clamp(min=40.0)).clamp(max=4.0)
        alpha, beta = s[:, 7] * deg, s[:, 8] * deg
        P, Q, R = s[:, 9] * deg, s[:, 10] * deg, s[:, 11] * deg

        # pitch: hold the commanded g, unless the angle of attack is at its limit, then hold that instead
        n_cmd = n_cmd.clamp(p['n_min'], p['n_max'])
        if p['n_tau'] > 0:
            self.n_model = self.n_model + (n_cmd - self.n_model) * min(dt / p['n_tau'], 1.0)
            n_cmd = self.n_model
        err = torch.minimum(n_cmd - self.nz, p['k_alpha'] / gain * (p['alpha_limit_deg'] - alpha))
        err = torch.maximum(err, p['k_alpha'] / gain * (p['alpha_min_deg'] - alpha))
        el_min, el_max = model.u_min[1], model.u_max[1]
        self.int_n = (self.int_n - p['ki_n'] * gain * err * dt).clamp(el_min, el_max)
        elevator = (self.int_n - p['kp_n'] * gain * err + p['kq'] * gain * Q).clamp(el_min, el_max)

        # roll: hold the commanded roll rate (positive aileron rolls left in this model)
        p_max = p['p_max_deg'] * (0.2 + 0.8 * ((p['alpha_limit_deg'] - alpha) / p['roll_fade_deg']).clamp(0, 1))
        if self.roll_table is not None:
            p_max = torch.minimum(p_max, p['roll_margin'] * self._roll_limit(s[:, 2], s[:, 6]))
        p_cmd = torch.maximum(torch.minimum(p_cmd * deg, p_max), -p_max)
        if p['p_tau'] > 0:
            self.p_model = self.p_model + (p_cmd - self.p_model) * min(dt / p['p_tau'], 1.0)
            p_cmd = self.p_model
        err_p = p_cmd - P
        ail_max = model.u_max[2]
        self.int_p = (self.int_p - p['ki_p'] * gain * err_p * dt).clamp(-ail_max, ail_max)
        aileron = (self.int_p - p['kp_p'] * gain * err_p).clamp(-ail_max, ail_max)

        # yaw: sideslip to zero and damping of any yaw rate beyond what the coordinated turn needs
        r_turn = G * torch.sin(s[:, 3]) * torch.cos(s[:, 4]) / s[:, 6].clamp(min=100.0) * deg
        rudder = (-p['k_beta'] * gain * beta + p['kr'] * gain * (R - r_turn)).clamp(model.u_min[3], model.u_max[3])

        thrust = model.u_min[0] + throttle.clamp(0, 1) * (model.u_max[0] - model.u_min[0])
        cmd = torch.stack((thrust, elevator, aileron, rudder), dim=-1)
        self.n_cmd, self.p_cmd = n_cmd, p_cmd / deg
        return 2 * (cmd - model.u_min) / (model.u_max - model.u_min) - 1

    def _roll_limit(self, alt, speed):
        """Bilinear interpolation of the roll-rate table (deg/s), held at the edges."""
        t = self.roll_table
        def axis(grid, x):
            x = x.clamp(grid[0], grid[-1])
            i = (torch.searchsorted(grid, x.contiguous(), right=True) - 1).clamp(0, len(grid) - 2)
            return i, (x - grid[i]) / (grid[i + 1] - grid[i])
        i, a = axis(t['alt'], alt)
        j, b = axis(t['speed'], speed)
        T = t['p_max']
        return (1 - a) * (1 - b) * T[i, j] + a * (1 - b) * T[i + 1, j] + (1 - a) * b * T[i, j + 1] + a * b * T[i + 1, j + 1]

    # ------------------------------------------------------------------ outer layer
    def autopilot(self, model, heading, climb, speed, vel):
        """heading, climb (rad) and speed (ft/s) to hold. Returns (n_cmd, p_cmd, throttle) for the inner layer."""
        p, s, dt = self.p, self._state(model), self.dt
        vt = s[:, 6].clamp(min=100.0)
        wrap = lambda a: torch.atan2(torch.sin(a), torch.cos(a))
        # how much of the turning and climbing authority the speed allows
        margin = ((vt - p['v_floor']) / (p['v_protect'] - p['v_floor'])).clamp(0, 1)

        # a target nearly behind (within 10 deg of 180) could be reached turning either way, and tiny differences would
        # pick the side; keep turning the way the aircraft is already turning, or clearly (15 deg) banked, or else right
        err = wrap(heading - s[:, 5])
        behind = err.abs() > math.radians(170)
        side = torch.where(self.turn_side != 0, self.turn_side,
                           torch.where(s[:, 3].abs() > math.radians(15), torch.sign(s[:, 3]), torch.ones_like(err)))
        err = torch.where(behind, side * err.abs(), err)
        self.turn_side = torch.where(behind, side, torch.zeros_like(side))
        turn_rate = p['k_heading'] * err
        bank_max = math.radians(p['bank_max_deg']) * (0.3 + 0.7 * margin)
        alpha = s[:, 7] * 180 / math.pi
        n_avail = (self.nz.abs() / (alpha + 1.0).clamp(min=2.0)) * (p['alpha_turn_deg'] + 1.0)
        bank_max = torch.minimum(bank_max, torch.acos((1.0 / n_avail.clamp(min=1.05)).clamp(max=1.0)))
        bank_cmd = torch.maximum(torch.minimum(torch.atan(vt * turn_rate / G), bank_max), -bank_max)
        p_cmd = p['k_bank'] * wrap(bank_cmd - s[:, 3])

        gamma = torch.asin((vel[:, 2] / vt).clamp(-1, 1))
        climb = torch.minimum(climb, math.radians(25) * (2 * margin - 1))     # too slow: nose down to get speed back
        fast = ((vt - p['v_fast']) / (p['v_max'] - p['v_fast'])).clamp(0, 1)
        climb = torch.maximum(climb, math.radians(-25) + math.radians(35) * fast)   # too fast: nose up to +10 deg
        gamma_rate = p['k_climb'] * (climb - gamma)
        n_cmd = ((torch.cos(gamma) + vt * gamma_rate / G) / torch.cos(s[:, 3]).clamp(min=0.2)).clamp(min=p['n_push'])

        err_v = speed - vt
        raw = self.int_v + p['kp_v'] * err_v
        winding_up = ((raw > 1) & (err_v > 0)) | ((raw < 0) & (err_v < 0))     # throttle already at a stop
        self.int_v = torch.where(winding_up, self.int_v, (self.int_v + p['ki_v'] * err_v * dt).clamp(0, 1))
        throttle = raw.clamp(0, 1)
        self.bank_cmd = bank_cmd
        return n_cmd, p_cmd, throttle

    def action(self, model, heading, climb, speed):
        """Hold heading, climb angle and speed: the model's normalised controls for this simulation step."""
        vel = self._measure(self._state(model))
        return self.surfaces(model, *self.autopilot(model, heading, climb, speed, vel))

    def stick_action(self, model, n_cmd, p_cmd, throttle):
        """Inner layer only, for a pilot or a policy that commands g and roll rate itself."""
        self._measure(self._state(model))
        return self.surfaces(model, n_cmd, p_cmd, throttle)
