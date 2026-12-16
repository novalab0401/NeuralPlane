import atexit
import contextlib
import math
import os
import weakref
import numpy as np
import torch

FT = 0.3048
# LAG's JSBSim data folder (a submodule of LAG: git submodule update --init envs/JSBSim/data)
LAG_DATA = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', '..', 'LAG', 'envs', 'JSBSim', 'data'))
LAG_ORIGIN = (120.0, 60.0, 0.0)   # longitude, latitude, altitude of LAG's battle-field centre

_READ = ('position/lat-geod-deg', 'position/long-gc-deg', 'position/h-sl-ft', 'attitude/phi-rad', 'attitude/theta-rad',
         'attitude/psi-rad', 'velocities/vt-fps', 'aero/alpha-rad', 'aero/beta-rad', 'velocities/p-rad_sec',
         'velocities/q-rad_sec', 'velocities/r-rad_sec', 'velocities/v-north-fps', 'velocities/v-east-fps',
         'velocities/v-down-fps', 'propulsion/engine/thrust-lbs', 'fcs/elevator-pos-deg', 'fcs/left-aileron-pos-deg',
         'fcs/rudder-pos-deg', 'fcs/lef-pos-deg')


@contextlib.contextmanager
def _quiet():
    """JSBSim's C++ core prints a banner on load and warnings on unload; keep them off the console."""
    null = os.open(os.devnull, os.O_WRONLY)
    saved = os.dup(1), os.dup(2)
    os.dup2(null, 1), os.dup2(null, 2)
    try:
        yield
    finally:
        os.dup2(saved[0], 1), os.dup2(saved[1], 2)
        for fd in (null, *saved):
            os.close(fd)


def bridge_commands(cmd, mach, damper, throttle_max=0.9):
    """
    F16FlightControl's surface commands (n, 4) float64 [thrust lb, elevator, aileron, rudder deg, F16Model's signs]
    to LAG's F-16 inputs, given the aircraft's Mach and yaw-damper input (fcs/yaw-rate-norm + fcs/yaw-load-norm, last
    step's). Shared by JSBSimF16Model (JSBSim itself) and LAGF16Model (its GPU port), so both get the same inputs.
    """
    elevator = cmd[:, 1] / 25.0
    # f16.xml scales the aileron down with Mach after the actuator (1 at M0 to 0.15 at M1); divide it out
    mach_gain = (1.0 - 0.85 * mach.clamp(0.0, 1.0)).clamp(min=0.15)
    aileron = (-cmd[:, 2] / 21.5 / mach_gain).clamp(-1.0, 1.0)
    # rudder: each step the actuator restarts from the yaw damper's output (kp 0.1055) and moves one step of the
    # 0.4 s actuator at the 1/120 s the FCS was loaded with; solve for the command that leaves it at the target
    kp, step = 0.1055, 2.0 / 0.4 / 120
    target = cmd[:, 3] / 30.0
    small = (target - kp * damper) / (1 + kp)
    side = torch.where(small >= 0, step, -step)
    big = (target - side).clamp(-1.0, 1.0) / kp - damper
    rudder = torch.where(small.abs() <= step, small, big)
    throttle = ((cmd[:, 0] - 1000.0) / 18000.0).clamp(0.0, 1.0) * throttle_max
    return {'fcs/elevator-cmd-norm': elevator, 'fcs/aileron-cmd-norm': aileron,
            'fcs/rudder-cmd-norm': rudder, 'fcs/throttle-cmd-norm': throttle}


_MODELS = weakref.WeakSet()


@atexit.register
def _close_all():
    with _quiet():
        for model in list(_MODELS):
            model.fdm = [None] * model.n


class JSBSimF16Model:
    """
    LAG's aircraft, the JSBSim F-16, behind the same interface as F16Model, so BVREnv and F16FlightControl run on it
    unchanged. One JSBSim instance per aircraft, stepped on the CPU at 60 Hz.

    Each aircraft is set up as LAG's AircraftSimulator.reload does it: the f16 model from LAG's data folder, the same
    origin, initial conditions, engine started and in steady state, landing gear raised (LAG used to leave it down
    until LAG/envs/JSBSim/core/simulatior.py was changed on 2026-12-07; gear_down: true reproduces that). Also as in LAG:
    - the throttle lever is limited to 0.9 (LAG's catalog limit). The F-16 throttle channel doubles the lever, and
      above half lever the F100 is in afterburner, so 0.9 is 80% afterburner, not military power.

    Controls come in F16Model's normalised form [thrust, elevator, aileron, rudder] in [-1, 1] and are passed as
    surface commands, so the same flight controller flies both aircraft:
    - fcs/fbw-override = 1 routes elevator and aileron commands straight to the surface actuators instead of through
      JSBSim's own g and roll-rate loops. The yaw channel has no such switch: JSBSim adds a yaw damper (a PID on yaw
      rate and side load, with no washout) that fights any steady turn, and in f16.xml that PID writes its output to
      the same property as the rudder actuator, so each step the actuator restarts from the damper's output and the
      pilot's command only moves it 0.042 (one step of the 0.4 s actuator, at the 1/120 s the FCS was loaded with) from there. Left alone, LAG's F-16 turns
      with about 2 deg of sideslip. The rudder command is therefore solved so the rudder ends where the controller
      wants it (see bridge_commands); this can need commands beyond LAG's [-1, 1], as the override for pitch and roll
      also goes beyond what a LAG agent does;
    - signs and ranges match the NeuralPlane model (elevator 25 deg, aileron 21.5 deg, rudder 30 deg), except
      that a positive aileron rolls right here and left in NeuralPlane. f16.xml scales the aileron by 1 - 0.85 Mach
      after the actuator; the command is divided by that scale, so the deflection is the one asked for up to the
      scaled limit (at Mach 0.65 at most 45% of 21.5 deg). That limit is LAG's F-16's roll authority, and
      F16FlightControl limits its roll-rate command to it on both aircraft (roll_limit);
    - the thrust channel is a throttle fraction: (thrust - 1000 lb) / 18000 lb, times LAG's 0.9 lever limit. A
      controller's throttle fraction therefore means the same lever position here and on the NeuralPlane F-16 with
      engine_model: f100.
    """

    def __init__(self, config, n, device='cpu', random_seed=None):
        self.config, self.n = config, n
        self.device = torch.device(device)
        self.dt = 1 / 60
        self.num_states, self.num_controls = 12, 5
        self.gear_down = getattr(config, 'gear_down', False)
        self.throttle_max = getattr(config, 'throttle_max', 0.9)
        # same normalisation as F16Model, so a controller's output means the same on both
        self.u_min = torch.tensor([1000.0, -25.0, -21.5, -30.0], device=self.device)
        self.u_max = torch.tensor([19000.0, 25.0, 21.5, 30.0], device=self.device)
        self.u_rate = torch.tensor([10000.0, 60.0, 80.0, 120.0], device=self.device)
        z = lambda *shape: torch.zeros(shape, device=self.device)
        self.s, self.u = z(n, self.num_states), z(n, self.num_controls)
        self.recent_s, self.recent_u = z(n, self.num_states), z(n, self.num_controls)
        self.vel = z(n, 3)                    # (north, east, up) ft/s, from JSBSim
        self.accel = z(n)                     # magnitude of the inertial acceleration, ft/s^2
        self.active = torch.ones(n, dtype=torch.bool, device=self.device)   # aircraft to step; others are frozen
        self.failed = torch.zeros(n, dtype=torch.bool, device=self.device)  # JSBSim stopped (crash, numeric failure)
        self.fdm = [None] * n
        self.lon0, self.lat0, self.alt0 = LAG_ORIGIN
        _MODELS.add(self)
        if not os.path.exists(os.path.join(LAG_DATA, 'aircraft', 'f16', 'f16.xml')):
            raise FileNotFoundError(f'JSBSim F-16 not found under {LAG_DATA}; run "git submodule update --init envs/JSBSim/data" in LAG')

    # ------------------------------------------------------------------ set up
    def set_state(self, rows, s, u):
        """Start the masked aircraft from NeuralPlane states s (k, 12) and controls u (k, 5)."""
        import pymap3d
        idx = rows.nonzero().squeeze(-1).tolist()
        s, u = s.cpu().double().numpy(), u.cpu().double().numpy()
        for j, i in enumerate(idx):
            n_ft, e_ft, alt, phi, theta, psi, vt, alpha, beta, p, q, r = s[j]
            lat, lon, _ = pymap3d.ned2geodetic(n_ft * FT, e_ft * FT, 0.0, self.lat0, self.lon0, self.alt0)
            with _quiet():
                self.fdm[i] = None
                f = __import__('jsbsim').FGFDMExec(LAG_DATA)
                f.set_debug_level(0)
                f.load_model('f16')
            f.set_dt(self.dt)
            ic = {'ic/long-gc-deg': lon, 'ic/lat-geod-deg': lat, 'ic/h-sl-ft': alt, 'ic/terrain-elevation-ft': 0.0,
                  'ic/psi-true-deg': math.degrees(psi) % 360, 'ic/theta-deg': math.degrees(theta), 'ic/phi-deg': math.degrees(phi),
                  'ic/u-fps': vt * math.cos(alpha) * math.cos(beta), 'ic/v-fps': vt * math.sin(beta),
                  'ic/w-fps': vt * math.sin(alpha) * math.cos(beta),
                  'ic/p-rad_sec': p, 'ic/q-rad_sec': q, 'ic/r-rad_sec': r, 'ic/roc-fpm': 0.0}
            for key, value in ic.items():
                f[key] = float(value)
            # fuel_tanks_lbs: starting fuel per tank (lb), set before RunIC so mass, CG and inertia start from it,
            # as LAGF16(tank_contents=...) does. Off by default (LAG's f16.xml: 1,500 lb in each internal tank).
            for k, lbs in enumerate(getattr(self.config, 'fuel_tanks_lbs', None) or []):
                f[f'propulsion/tank[{k}]/contents-lbs'] = float(lbs)
            if not f.run_ic():
                raise RuntimeError('JSBSim failed to init simulation conditions.')
            propulsion = f.get_propulsion()
            for k in range(propulsion.get_num_engines()):
                propulsion.get_engine(k).init_running()
            f['fcs/throttle-cmd-norm'] = self._throttle(u[j, 0])
            propulsion.get_steady_state()
            f['fcs/fbw-override'] = 1.0
            if not self.gear_down:
                f['gear/gear-cmd-norm'] = 0.0
                f['gear/gear-pos-norm'] = 0.0
            self.fdm[i] = f
        self.failed[rows] = False
        self.active[rows] = True
        self._read(idx, first=True)
        self.recent_s[rows], self.recent_u[rows] = self.s[rows], self.u[rows]

    @staticmethod
    def _rudder_command(target, damper, kp=0.1055, step=2.0 / 0.4 / 120):
        """
        The rudder-cmd-norm that leaves the rudder at target (normalised), given the damper input (yaw-rate-norm +
        yaw-load-norm). In f16.xml the rudder ends each step at pid + clip(command, +-step), with
        pid = clip(kp (command + damper), -1, 1); its integral and derivative gains are negligible.
        """
        small = (target - kp * damper) / (1 + kp)
        if abs(small) <= step:
            return small
        side = math.copysign(step, small)
        pid = float(np.clip(target - side, -1.0, 1.0))
        return pid / kp - damper

    def _throttle(self, thrust_lbs):
        return float(np.clip((thrust_lbs - 1000.0) / 18000.0, 0.0, 1.0)) * self.throttle_max

    # ------------------------------------------------------------------ stepping
    def _read(self, idx, first=False):
        import pymap3d
        if not idx:
            return
        raw = np.array([[self.fdm[i][p] for p in _READ] for i in idx])
        n_m, e_m, _ = pymap3d.geodetic2ned(raw[:, 0], raw[:, 1], raw[:, 2] * FT, self.lat0, self.lon0, self.alt0)
        s = np.stack((np.asarray(n_m) / FT, np.asarray(e_m) / FT, raw[:, 2], raw[:, 3], raw[:, 4],
                      np.arctan2(np.sin(raw[:, 5]), np.cos(raw[:, 5])), *raw[:, 6:12].T), axis=1)
        vel = np.stack((raw[:, 12], raw[:, 13], -raw[:, 14]), axis=1)
        t = lambda x: torch.tensor(x, dtype=torch.float32, device=self.device)
        index = torch.tensor(idx, device=self.device)
        vel_t = t(vel)
        accel = (vel_t - self.vel[index]).norm(dim=-1) / self.dt
        self.accel[index] = torch.zeros_like(accel) if first else accel
        self.vel[index] = vel_t
        self.s[index] = t(s)
        # float64 copy for a controller that wants it (F16FlightControl measure_float64)
        if getattr(self, 's64', None) is None:
            self.s64 = torch.zeros((self.n, 12), dtype=torch.float64, device=self.device)
        self.s64[index] = torch.tensor(s, dtype=torch.float64, device=self.device)
        # controls as positions, in F16Model's convention (aileron sign flipped), lef in deg
        self.u[index] = t(np.stack((raw[:, 15], raw[:, 16], -raw[:, 17], raw[:, 18], raw[:, 19]), axis=1))

    def update(self, action):
        """One 1/60 s step of every active aircraft. action: (n, 4) normalised [thrust, elevator, aileron, rudder]."""
        cmd = self.u_min + (action.clamp(-1, 1) + 1) / 2 * (self.u_max - self.u_min)
        cmd = cmd.cpu().double()
        self.recent_s, self.recent_u = self.s.clone(), self.u.clone()
        idx = (self.active & ~self.failed).nonzero().squeeze(-1).tolist()
        ok = []
        if idx:
            mach = torch.tensor([self.fdm[i]['velocities/mach'] for i in idx], dtype=torch.float64)
            damper = torch.tensor([self.fdm[i]['fcs/yaw-rate-norm'] + self.fdm[i]['fcs/yaw-load-norm'] for i in idx], dtype=torch.float64)
            inputs = {k: v.numpy() for k, v in bridge_commands(cmd[idx], mach, damper, self.throttle_max).items()}
        for j, i in enumerate(idx):
            f = self.fdm[i]
            for name, values in inputs.items():
                f[name] = float(values[j])
            if f.run():
                ok.append(i)
            else:
                self.failed[i] = True
        self._read(ok)
        if self.failed.any():
            self.s[self.failed] = float('nan')

    # ------------------------------------------------------------------ what BVREnv and the probes read
    def get_acceleration(self):
        """Inertial acceleration; only its magnitude is meaningful here (BVREnv checks it against the g limit)."""
        return self.accel, torch.zeros_like(self.accel), torch.zeros_like(self.accel)

    def get_position(self):
        return self.s[:, 0], self.s[:, 1], self.s[:, 2]

    def get_posture(self):
        return self.s[:, 3], self.s[:, 4], self.s[:, 5]

    def get_vt(self):
        return self.s[:, 6]

    def get_EAS2TAS(self):
        """The control policy observes this; computed from altitude exactly as F16Model does, so its input means the same."""
        tfac = 1 - .703e-5 * self.s[:, 2]
        return torch.sqrt(1 / torch.pow(tfac, 4.14))

    def get_TAS(self):
        return self.s[:, 6]

    def get_AOA(self):
        return self.s[:, 7]

    def get_AOS(self):
        return self.s[:, 8]

    def get_angular_velocity(self):
        return self.s[:, 9], self.s[:, 10], self.s[:, 11]

    def property(self, name):
        """Any JSBSim property of every aircraft, for diagnostics."""
        return torch.tensor([f[name] if f is not None else float('nan') for f in self.fdm], device=self.device)
