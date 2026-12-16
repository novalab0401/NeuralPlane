"""
LAG's F-16 (JSBSim 1.1 with LAG/envs/JSBSim/data/aircraft/f16/f16.xml) ported to PyTorch, n aircraft at once on the GPU.

The point is that a policy trained on this aircraft flies the same in LAG. Everything below follows the JSBSim v1.1.10
source and LAG's setup step by step, rather than a model of an F-16 in general:

- equations of motion as FGPropagate / FGAccelerations: Earth-centred inertial frame, rotating WGS84 Earth, J2 gravity,
  attitude quaternion; integrators as JSBSim's defaults (rates: rectangular / Adams-Bashforth 2, positions:
  rectangular / Adams-Bashforth 3); dt 1/60 s as LAG sets it;
- the model order of FGFDMExec::Run: propagate, gravity, atmosphere, flight control (which therefore reads the angle
  of attack, Mach, load factor ... of the previous step), mass balance, auxiliary, propulsion, aerodynamics, forces,
  accelerations;
- the aerodynamic functions and the flight-control channels are read from f16.xml and evaluated as JSBSim does,
  including what LAG's aircraft does that the XML alone would not say: the control components run with the 1/120 s
  time step JSBSim had when LAG loaded the model (LAG sets 1/60 s only afterwards), so actuators move at half their
  XML rates; the yaw damper and the rudder actuator write the same property; the leading-edge flap's aerodynamic
  effect follows its switch at once;
- mass, centre of gravity and inertia from the empty aircraft, pilot and fuel tanks (FGMassBalance), fuel burnt by
  the F100 (FGTurbine fuel flow) drawn equally from the two internal tanks;
- the F100 engine as FGTurbine: idle / military / afterburner tables, the spool-rate law, augmentation method 2;
  fuel starvation (FGPropulsion::ConsumeFuel sets Starved when no tank has fuel, before draining; the next step's
  FGTurbine::Calculate then runs Off(): no thrust, fuel flow and N2 wind down; added 2026-12-15);
- the standard atmosphere: FGStandardAtmosphere's own formulas (geopotential altitude, the 1976 temperature
  layers, pressure from each layer's lapse rate, density P / (R T)) with JSBSim's constants. Until 2026-12-08 it was
  a table of JSBSim's values every 10 ft (std_atmosphere.npz, still used with atmosphere='table'), whose linear
  interpolation is off by about 1e-8 relative: small, but fed in every step it kept LAG and the port apart in closed
  loop (renders/lag_transfer/robust/WORKLOG.md).
Not modelled: ground contact, turbulence (LAG has none). The speedbrake is: f16.xml deploys it by itself (AoA >= 53 deg, or
velocities/v-fps <= 18, the body lateral velocity), and its channel is read from the XML like the others.

State and properties are float64: positions are kept in the inertial frame (about 2e7 ft) like JSBSim's.
Checked against JSBSim with renders/lag_transfer/scripts/parity_lag_f16.py.
"""
import math
import os
import xml.etree.ElementTree as ET
import numpy as np
import torch

LAG_DATA = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', '..', 'LAG', 'envs', 'JSBSim', 'data'))
ATMOSPHERE = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'F16', 'lag_match', 'std_atmosphere.npz')

# FGInertial (WGS84) and FGJSBBase constants
OMEGA = 0.00007292115
GM = 14.0764417572E15
J2 = 1.08262982E-03
A_EARTH = 20925646.32546
B_EARTH = 20855486.5951
EC = B_EARTH / A_EARTH
EC2 = EC * EC
E2 = 1.0 - EC2
C_EARTH = A_EARTH * E2
G_STD = 9.80665 / 0.3048
LB2SLUG = 1.0 / 32.174049       # FGJSBBase::lbtoslug
FCS_DT = 1.0 / 120.0          # the time step JSBSim's flight-control components were built with when LAG loaded the model
SIM_DT = 1.0 / 60.0
STD_SL_PRESSURE = 2116.228


# ---------------------------------------------------------------------------------------------- small vector helpers
def cross(a, b):
    return torch.stack((a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                        a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                        a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]), dim=-1)


def mv(M, v):
    return torch.einsum('nij,nj->ni', M, v)


def quat_to_T(q):
    """FGQuaternion::GetT: the transform from the reference frame to the body frame."""
    q0, q1, q2, q3 = q.unbind(-1)
    return torch.stack((
        torch.stack((q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2 * (q1 * q2 + q0 * q3), 2 * (q1 * q3 - q0 * q2)), -1),
        torch.stack((2 * (q1 * q2 - q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2 * (q2 * q3 + q0 * q1)), -1),
        torch.stack((2 * (q1 * q3 + q0 * q2), 2 * (q2 * q3 - q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3), -1)), -2)


def T_to_quat(T):
    """FGMatrix33::GetQuaternion (T row-major here: T[r][c])."""
    t = torch.stack((1 + T[:, 0, 0] + T[:, 1, 1] + T[:, 2, 2], 1 + T[:, 0, 0] - T[:, 1, 1] - T[:, 2, 2],
                     1 - T[:, 0, 0] + T[:, 1, 1] - T[:, 2, 2], 1 - T[:, 0, 0] - T[:, 1, 1] + T[:, 2, 2]), -1)
    idx = t.argmax(-1)
    q = torch.zeros(T.shape[0], 4, dtype=T.dtype, device=T.device)
    # data[] in JSBSim is column-major: data[7]-data[5] = T(2,3)-T(3,2), data[2]-data[6] = T(3,1)-T(1,3), data[3]-data[1] = T(1,2)-T(2,1)
    a, b, c = T[:, 1, 2] - T[:, 2, 1], T[:, 2, 0] - T[:, 0, 2], T[:, 0, 1] - T[:, 1, 0]
    d, e, f = T[:, 0, 1] + T[:, 1, 0], T[:, 2, 0] + T[:, 0, 2], T[:, 1, 2] + T[:, 2, 1]
    s = 0.5 * torch.sqrt(t.gather(1, idx[:, None]).squeeze(1))
    k = 0.25 / s
    cand = [torch.stack((s, k * a, k * b, k * c), -1), torch.stack((k * a, s, k * d, k * e), -1),
            torch.stack((k * b, k * d, s, k * f), -1), torch.stack((k * c, k * e, k * f, s), -1)]
    for i in range(4):
        q = torch.where((idx == i)[:, None], cand[i], q)
    return q


def euler_from_T(T):
    """FGMatrix33::GetEuler on the local-to-body transform: (phi, theta, psi in [0, 2 pi))."""
    theta = torch.asin((-T[:, 0, 2]).clamp(-1, 1))
    phi = torch.atan2(T[:, 1, 2], T[:, 2, 2])
    psi = torch.atan2(T[:, 0, 1], T[:, 0, 0])
    psi = torch.where(psi < 0, psi + 2 * math.pi, psi)
    return phi, theta, psi


def euler_to_T(phi, theta, psi):
    """Local-to-body transform from Euler angles (3-2-1)."""
    cp, sp, ct, st, cs, ss = torch.cos(phi), torch.sin(phi), torch.cos(theta), torch.sin(theta), torch.cos(psi), torch.sin(psi)
    return torch.stack((
        torch.stack((ct * cs, ct * ss, -st), -1),
        torch.stack((sp * st * cs - cp * ss, sp * st * ss + cp * cs, sp * ct), -1),
        torch.stack((cp * st * cs + sp * ss, cp * st * ss - sp * cs, cp * ct), -1)), -2)


# ---------------------------------------------------------------------------------------------- tables and XML functions
class Table:
    """FGTable: 1D or 2D linear interpolation, factors clamped to [0, 1] (values held beyond the ends)."""

    def __init__(self, el, device, dtype):
        iv = el.findall('independentVar')
        self.row = iv[0].text.strip()
        self.col = iv[1].text.strip() if len(iv) > 1 else None
        if self.col is not None and iv[0].get('lookup') == 'column':
            self.row, self.col = self.col, self.row
        lines = [ln.split() for ln in el.find('tableData').text.strip().splitlines() if ln.strip()]
        t = lambda x: torch.tensor(np.array(x, dtype=float), dtype=dtype, device=device)
        if self.col is None:
            data = np.array(lines, dtype=float)
            self.rk, self.v = t(data[:, 0]), t(data[:, 1])
        else:
            self.ck = t([float(x) for x in lines[0]])
            data = np.array(lines[1:], dtype=float)
            self.rk, self.v = t(data[:, 0]), t(data[:, 1:])

    @staticmethod
    def _axis(keys, x):
        i = (torch.searchsorted(keys, x.contiguous(), right=True) - 1).clamp(0, len(keys) - 2)
        f = ((x - keys[i]) / (keys[i + 1] - keys[i])).clamp(0, 1)
        return i, f

    def __call__(self, bus):
        i, a = self._axis(self.rk, bus.get(self.row))
        if self.col is None:
            return self.v[i] + a * (self.v[i + 1] - self.v[i])
        j, b = self._axis(self.ck, bus.get(self.col))
        c1 = self.v[i, j] + a * (self.v[i + 1, j] - self.v[i, j])
        c2 = self.v[i, j + 1] + a * (self.v[i + 1, j + 1] - self.v[i, j + 1])
        return c1 + b * (c2 - c1)


def compile_node(el, device, dtype):
    """A JSBSim <function> body as a callable on the property bus."""
    tag = el.tag
    if tag == 'property':
        name = el.text.strip()
        return lambda bus: bus.get(name)
    if tag == 'value':
        v = float(el.text)
        return lambda bus: torch.full_like(bus.ref, v)
    if tag == 'table':
        return Table(el, device, dtype)
    kids = [compile_node(c, device, dtype) for c in el if c.tag not in ('description',)]
    if tag in ('function', 'product'):
        if tag == 'function':
            return kids[0]
        def prod(bus):
            out = kids[0](bus)
            for k in kids[1:]:
                out = out * k(bus)
            return out
        return prod
    if tag == 'sum':
        return lambda bus: sum(k(bus) for k in kids)
    if tag == 'cos':
        return lambda bus: torch.cos(kids[0](bus))
    if tag == 'sin':
        return lambda bus: torch.sin(kids[0](bus))
    raise NotImplementedError(tag)


# CUDA Graph capture (lag_f16_graph.py) cannot wait on the GPU for a Python decision. While this is True the two
# data-dependent shortcuts below take the branch-free form; the results are bit-for-bit the same either way.
GRAPH_SAFE = [False]


class Bus(dict):
    """The property tree: name -> (n,) tensor; unknown properties read as 0, like JSBSim's unset properties."""

    def __init__(self, n, device, dtype):
        super().__init__()
        self.ref = torch.zeros(n, dtype=dtype, device=device)

    def get(self, name):
        if name.startswith('-'):
            return -self.get(name[1:])
        v = dict.get(self, name)
        if v is None:
            try:
                return torch.full_like(self.ref, float(name))
            except ValueError:
                return self.ref
        return v


# ---------------------------------------------------------------------------------------------- flight-control components
# the surfaces FGFCS binds in several units at once (FGFCS::bind); the leading-edge flap is not one of them
_TIED = ['elevator', 'left-aileron', 'right-aileron', 'rudder', 'flap', 'speedbrake', 'spoiler']
TIED_DEG = {f'fcs/{s}-pos-deg' for s in _TIED}
TIED_RAD = {f'fcs/{s}-pos-rad' for s in _TIED}

class Component:
    def __init__(self, el):
        self.name = el.get('name')
        self.inputs = [i.text.strip() for i in el.findall('input')]
        self.outputs = [o.text.strip() for o in el.findall('output')]
        clip = el.find('clipto')
        self.clip = (float(clip.find('min').text), float(clip.find('max').text)) if clip is not None else None

    def write(self, bus, out):
        if self.clip is not None:
            out = out.clamp(*self.clip)
        for name in [self.name] + self.outputs:
            bus[name] = out
            # FGFCS ties a surface's -pos-deg and -pos-rad properties to one value (e.g. the speedbrake: the f16
            # writes fcs/speedbrake-pos-deg and the aerodynamics read fcs/speedbrake-pos-rad)
            if name in TIED_DEG:
                bus[name[:-4] + '-rad'] = out * (math.pi / 180.0)
            elif name in TIED_RAD:
                bus[name[:-4] + '-deg'] = out * (180.0 / math.pi)


class PureGain(Component):
    def __init__(self, el, dev, dt):
        super().__init__(el)
        self.gain = float(el.find('gain').text) if el.find('gain') is not None else 1.0

    def run(self, bus):
        self.write(bus, self.gain * bus.get(self.inputs[0]))


class ScheduledGain(PureGain):
    def __init__(self, el, dev, dt):
        super().__init__(el, dev, dt)
        self.table = Table(el.find('table'), dev, torch.float64)

    def run(self, bus):
        self.write(bus, self.gain * self.table(bus) * bus.get(self.inputs[0]))


class AerosurfaceScale(PureGain):
    def __init__(self, el, dev, dt):
        super().__init__(el, dev, dt)
        dom, rng = el.find('domain'), el.find('range')
        self.in_min, self.in_max = (float(dom.find('min').text), float(dom.find('max').text)) if dom is not None else (-1.0, 1.0)
        self.out_min, self.out_max = float(rng.find('min').text), float(rng.find('max').text)

    def run(self, bus):
        x = bus.get(self.inputs[0])
        out = torch.where(x > 0, x / self.in_max * self.out_max, torch.where(x < 0, x / self.in_min * self.out_min, torch.zeros_like(x)))
        self.write(bus, out * self.gain)


class Summer(Component):
    def __init__(self, el, dev, dt):
        super().__init__(el)
        self.bias = float(el.find('bias').text) if el.find('bias') is not None else 0.0

    def run(self, bus):
        out = self.bias
        for i in self.inputs:
            out = out + bus.get(i)
        self.write(bus, out)


class Switch(Component):
    OPS = {'lt': torch.lt, '<': torch.lt, 'le': torch.le, '<=': torch.le, 'gt': torch.gt, '>': torch.gt,
           'ge': torch.ge, '>=': torch.ge, 'eq': torch.eq, '==': torch.eq, 'ne': torch.ne, '!=': torch.ne}

    def __init__(self, el, dev, dt):
        super().__init__(el)
        self.default = el.find('default').get('value')
        self.tests = []
        for t in el.findall('test'):
            conds = [ln.split() for ln in t.text.strip().splitlines() if ln.strip()]
            self.tests.append((t.get('logic', 'AND'), t.get('value'), conds))

    def run(self, bus):
        out = bus.get(self.default)
        chosen = torch.zeros_like(bus.ref, dtype=torch.bool)
        for logic, value, conds in self.tests:
            res = [self.OPS[op](bus.get(a), bus.get(b)) for a, op, b in conds]
            ok = res[0]
            for r in res[1:]:
                ok = (ok & r) if logic == 'AND' else (ok | r)
            take = ok & ~chosen
            out = torch.where(take, bus.get(value), out)
            chosen = chosen | ok
        self.write(bus, out)


class Kinematic(Component):
    """FGKinemat: moves toward its input at the traverse rates; starts from its output property if it has one."""

    def __init__(self, el, dev, dt):
        super().__init__(el)
        sets = el.find('traverse').findall('setting')
        self.det = [float(s.find('position').text) for s in sets]
        self.times = [float(s.find('time').text) for s in sets]
        self.dt = dt
        self.state = None

    def run(self, bus):
        x = (bus.get(self.inputs[0]) * self.det[-1]).clamp(self.det[0], self.det[-1])
        out = bus.get(self.outputs[0]).clone() if self.outputs else (self.state if self.state is not None else torch.zeros_like(x))
        dt0 = torch.full_like(x, self.dt)
        key = (x.dtype, x.device)
        if getattr(self, '_tab_key', None) != key:        # made once: a host-to-device copy every step costs a sync
            self._tab = (torch.tensor(self.det, dtype=x.dtype, device=x.device), torch.tensor(self.times, dtype=x.dtype, device=x.device))
            self._tab_key = key
        det, times = self._tab
        for _ in range(len(self.det) + 1):
            eps = 2.0 * torch.finfo(x.dtype).eps * torch.maximum(x.abs(), out.abs())
            active = (dt0 > 0) & ((x - out).abs() > eps)
            # once nothing moves, further passes change nothing (out and dt0 are kept where not active)
            if not GRAPH_SAFE[0] and not bool(active.any()):
                break
            down = x < out
            ind = torch.where(down, torch.searchsorted(det, out.contiguous(), right=False), torch.searchsorted(det, out.contiguous(), right=True))
            ind = ind.clamp(1, len(self.det) - 1)
            tt = times[ind]
            instant = tt <= 0
            rate = (det[ind] - det[ind - 1]) / torch.where(instant, torch.ones_like(tt), tt)
            this_in = torch.minimum(torch.maximum(x, det[ind - 1]), det[ind])
            this_dt = (this_in - out).abs() / rate
            partial = dt0 < this_dt
            moved = torch.where(partial, out + torch.where(out < x, dt0 * rate, -dt0 * rate), this_in)
            new_out = torch.where(instant, x, moved)
            out = torch.where(active, new_out, out)
            dt0 = torch.where(active, torch.where(instant | partial, torch.zeros_like(dt0), dt0 - this_dt), dt0)
        self.state = out
        self.write(bus, out)


class PID(Component):
    """FGPID, non-standard form: kp e + ki integral (Adams-Bashforth 2, held while |trigger| > 1e-6) + kd de/dt."""

    def __init__(self, el, dev, dt):
        super().__init__(el)
        g = lambda k: float(el.find(k).text) if el.find(k) is not None else 0.0
        self.kp, self.ki, self.kd = g('kp'), g('ki'), g('kd')
        self.trigger = el.find('trigger').text.strip() if el.find('trigger') is not None else None
        self.dt = dt
        self.prev = self.integral = None

    def run(self, bus):
        x = bus.get(self.inputs[0])
        if self.prev is None:
            self.prev, self.integral = torch.zeros_like(x), torch.zeros_like(x)
        test = bus.get(self.trigger) if self.trigger else torch.zeros_like(x)
        delta = torch.where(test.abs() < 1e-6, 1.5 * x - 0.5 * self.prev, torch.zeros_like(x))
        self.integral = torch.where(test < 0, torch.zeros_like(x), self.integral) + self.ki * self.dt * delta
        out = self.kp * x + self.integral + self.kd * (x - self.prev) / self.dt
        self.prev = x
        self.write(bus, out)


class FCSFunction(Component):
    def __init__(self, el, dev, dt):
        super().__init__(el)
        self.f = compile_node(el.find('function'), dev, torch.float64)

    def run(self, bus):
        self.write(bus, self.f(bus))


COMPONENTS = {'pure_gain': PureGain, 'scheduled_gain': ScheduledGain, 'aerosurface_scale': AerosurfaceScale,
              'summer': Summer, 'switch': Switch, 'kinematic': Kinematic, 'pid': PID, 'fcs_function': FCSFunction}


# ---------------------------------------------------------------------------------------------- the aircraft
class LAGF16:
    """
    n JSBSim F-16s. Commands go into the property bus before step(), as a LAG agent (or the bridge in
    jsbsim_f16_model.py) sets them: fcs/elevator-cmd-norm, fcs/aileron-cmd-norm, fcs/rudder-cmd-norm,
    fcs/throttle-cmd-norm, fcs/fbw-override. Each step() is one JSBSim run() of 1/60 s.
    """

    def __init__(self, n, device='cuda:0', data_dir=LAG_DATA, aircraft='f16', atmosphere='formula', tank_contents=None):
        self.n, self.device, self.dtype = n, torch.device(device), torch.float64
        self.dt = SIM_DT
        dev, dt = self.device, self.dtype
        root = ET.parse(os.path.join(data_dir, 'aircraft', aircraft, f'{aircraft}.xml')).getroot()
        t = lambda x: torch.tensor(x, dtype=dt, device=dev)
        loc = lambda e: t([float(e.find(k).text) for k in ('x', 'y', 'z')])
        m = root.find('metrics')
        self.S = float(m.find('wingarea').text)
        self.b = float(m.find('wingspan').text)
        self.cbar = float(m.find('chord').text)
        self.rp = loc(m.find("location[@name='AERORP']"))
        self.eye = loc(m.find("location[@name='EYEPOINT']"))
        mb = root.find('mass_balance')
        g = lambda k: float(mb.find(k).text) if mb.find(k) is not None else 0.0
        self.base_J = t([[g('ixx'), -g('ixy'), g('ixz')], [-g('ixy'), g('iyy'), -g('iyz')], [g('ixz'), -g('iyz'), g('izz')]])
        self.empty_w = g('emptywt')
        self.empty_cg = loc(mb.find("location[@name='CG']"))
        self.points = [(float(p.find('weight').text), loc(p.find('location'))) for p in mb.findall('pointmass')]
        prop = root.find('propulsion')
        eng = prop.find('engine')
        self.thruster_loc = loc(eng.find('thruster').find('location'))
        self.tank_loc = torch.stack([loc(tk.find('location')) for tk in prop.findall('tank')])
        self.tank_init = t([float(tk.find('contents').text) for tk in prop.findall('tank')])
        # tank_contents: starting fuel per tank in lb (None = the XML's <contents>; LAG's f16.xml fills the two internal
        # tanks with 1,500 lb each of their 3,486 lb capacity). Same as setting propulsion/tank[i]/contents-lbs in
        # JSBSim before RunIC (JSBSimF16Model does that with the same config key, fuel_tanks_lbs).
        if tank_contents is not None:
            for k, lbs in enumerate(tank_contents):
                self.tank_init[k] = float(lbs)
        self._engine_tables(os.path.join(data_dir, 'engine', eng.get('file') + '.xml'))

        aero = root.find('aerodynamics')
        self.pre_functions = [(f.get('name'), compile_node(f, dev, dt)) for f in aero.findall('function')]
        self.axes = {ax.get('name'): [compile_node(f, dev, dt) for f in ax.findall('function')] for ax in aero.findall('axis')}
        self.channels = []
        for ch in root.find('flight_control').findall('channel'):
            comps = [COMPONENTS[c.tag](c, dev, FCS_DT) for c in ch if c.tag in COMPONENTS]
            self.channels.append((ch.get('name'), comps))

        atm = np.load(ATMOSPHERE)
        self.atm_alt = t(atm['alt'])
        self.atm = {k: t(atm[k]) for k in ('T', 'P', 'rho', 'a')}
        self.rho_sl = float(atm['rho'][0])
        self.a_sl = float(atm['a'][0])   # FGAtmosphere::StdDaySLsoundspeed
        self.atmosphere = atmosphere
        self._std_atmosphere_setup()
        self.omega = t([0.0, 0.0, OMEGA])
        self.bus = Bus(n, dev, dt)
        self.ic_gear_down = True
        self._alloc()

    # ------------------------------------------------------------------ setup
    def _engine_tables(self, path):
        el = ET.parse(path).getroot()
        self.mil_thrust = float(el.find('milthrust').text)
        self.max_thrust = float(el.find('maxthrust').text)
        bpr = float(el.find('bypassratio').text)
        self.tsfc, self.atsfc = float(el.find('tsfc').text), float(el.find('atsfc').text)
        self.idle_n2, self.max_n2 = float(el.find('idlen2').text), float(el.find('maxn2').text)
        self.n2_up_delay, self.n2_down_delay = 1.0 * 90.0 / (bpr + 3.0), 3.0 * 90.0 / (bpr + 3.0)
        self.n2_spindown = 2.0             # FGTurbine default; F100-PW-229.xml has no <n2spindown>
        self.idle_ff = self.mil_thrust ** 0.2 * 107.0
        self.eng_tables = {f.get('name'): Table(f.find('table'), self.device, self.dtype) for f in el.findall('function')}

    # ------------------------------------------------------------------ FGStandardAtmosphere (JSBSim 1.1)
    _ATM_H = (0.0, 36089.2388, 65616.7979, 104986.8766, 154199.4751, 167322.8346, 232939.6325, 278385.8268, 298556.4304)
    _ATM_T = (518.67, 389.97, 389.97, 411.57, 487.17, 487.17, 386.37, 336.5028, 336.5028)

    def _std_atmosphere_setup(self):
        """Constants and pressure breakpoints exactly as FGStandardAtmosphere computes them (no bias, no gradient,
        dry air): FGJSBBase / FGAtmosphere constants, CalculateLapseRates, CalculatePressureBreakpoints."""
        fttom, kgtoslug = 0.3048, 0.06852168
        rstar = 8.31432 * kgtoslug / ((fttom * fttom) * 1.8)          # KelvinToRankine(fttom * fttom)
        mair = 28.9645 * kgtoslug / 1000.0
        self.atm_R = rstar / mair                                     # Rdry = Reng with no water vapour
        self.atm_g0 = 9.80665 / fttom
        self.atm_re = 6356766.0 / fttom                               # FGStandardAtmosphere::EarthRadius
        H, T = self._ATM_H, self._ATM_T
        self.atm_L = [(T[b + 1] - T[b]) / (H[b + 1] - H[b]) for b in range(len(H) - 1)]
        P = [2116.228]                                                # StdDaySLpressure
        for b in range(len(H) - 1):
            L, Tmb, dH = self.atm_L[b], T[b], H[b + 1] - H[b]
            if L != 0.0:
                P.append(P[b] * (Tmb / (Tmb + L * dH)) ** (self.atm_g0 / (self.atm_R * L)))
            else:
                P.append(P[b] * math.exp(-self.atm_g0 * dH / (self.atm_R * Tmb)))
        self.atm_Pb = P

    def _std_atmosphere(self, alt):
        """Temperature (R), pressure (psf), density (slug/ft3) and speed of sound (ft/s) at geometric altitude alt (ft),
        as FGAtmosphere::Calculate with FGStandardAtmosphere::GetTemperature / GetPressure (altitudes 0 to 65,617 ft
        geopotential are the first two layers; the formulas below cover all the layers of the table)."""
        H, Tt, L, Pb = self._ATM_H, self._ATM_T, self.atm_L, self.atm_Pb
        re = self.atm_re
        gp = alt * re / (re + alt)                                    # GeopotentialAltitude
        dev, dt = alt.device, alt.dtype
        key = (dev, dt)
        if getattr(self, '_atm_key', None) != key:        # made once: a host-to-device copy every step costs a sync
            self._atm_tab = (torch.tensor(H, device=dev, dtype=dt), torch.tensor(Tt, device=dev, dtype=dt),
                             torch.tensor(L, device=dev, dtype=dt), torch.tensor(Pb, device=dev, dtype=dt))
            self._atm_key = key
        Hs, Ts, L_t, Pb_t = self._atm_tab
        # temperature: the table, linear between rows, held at its ends (FGTable)
        i = (torch.searchsorted(Hs, gp.contiguous(), right=True) - 1).clamp(0, len(H) - 2)
        fr = ((gp - Hs[i]) / (Hs[i + 1] - Hs[i])).clamp(0.0, 1.0)
        T = Ts[i] + fr * (Ts[i + 1] - Ts[i])
        # pressure: the layer whose base is the highest below gp (at most the second-to-last row)
        b = (torch.searchsorted(Hs[1:-1], gp.contiguous(), right=True)).clamp(0, len(H) - 2)
        base = Hs[b]
        # Tmb = GetTemperature(GeometricAltitude(BaseAlt)): the table at the base, through the two conversions
        geo_base = base * re / (re - base)
        gp_base = geo_base * re / (re + geo_base)
        j = (torch.searchsorted(Hs, gp_base.contiguous(), right=True) - 1).clamp(0, len(H) - 2)
        frb = ((gp_base - Hs[j]) / (Hs[j + 1] - Hs[j])).clamp(0.0, 1.0)
        Tmb = Ts[j] + frb * (Ts[j + 1] - Ts[j])
        Lmb = L_t[b]
        Pbase = Pb_t[b]
        dH = gp - base
        lapse = Lmb != 0.0
        safe_L = torch.where(lapse, Lmb, torch.ones_like(Lmb))
        P = torch.where(lapse, Pbase * (Tmb / (Tmb + safe_L * dH)) ** (self.atm_g0 / (self.atm_R * safe_L)),
                        Pbase * torch.exp(-self.atm_g0 * dH / (self.atm_R * Tmb)))
        rho = P / (self.atm_R * T)
        a = torch.sqrt(1.4 * self.atm_R * T)
        return {'T': T, 'P': P, 'rho': rho, 'a': a}

    def _alloc(self):
        z = lambda *s: torch.zeros(s, dtype=self.dtype, device=self.device)
        n = self.n
        self.q, self.pqri, self.r_i, self.v_i = z(n, 4), z(n, 3), z(n, 3), z(n, 3)
        self.qdot_hist = z(n, 4)
        self.pqridot_hist = z(n, 3)
        self.vi_hist = z(3, n, 3)          # inertial velocity history for Adams-Bashforth 3
        self.uvwidot_hist = z(2, n, 3)     # inertial acceleration history for Adams-Bashforth 2
        self.epa = z(n)
        self.pqridot, self.uvwidot, self.body_accel, self.uvwdot = z(n, 3), z(n, 3), z(n, 3), z(n, 3)
        self.n2, self.fuel_flow = z(n), z(n)
        self.augmenting = torch.zeros(n, dtype=torch.bool, device=self.device)   # FGTurbine::Augmentation, from the last step
        self.starved = torch.zeros(n, dtype=torch.bool, device=self.device)      # FGEngine::Starved, set by the last ConsumeFuel
        self.tanks = self.tank_init.repeat(n, 1)
        self.alive = torch.ones(n, dtype=torch.bool, device=self.device)
        self.gear = z(n)                   # gear position (0 up, 1 down)
        self.cg_last = z(n, 3)             # FGMassBalance::vXYZcg of the last evaluation (0 in a new FGFDMExec)

    # ------------------------------------------------------------------ geometry
    def _location(self, r_ecef):
        """FGLocation: longitude, geocentric and geodetic latitude, altitude ASL (radius - sea-level radius), Tec2l."""
        x, y, zc = r_ecef.unbind(-1)
        rxy = torch.sqrt(x * x + y * y)
        radius = r_ecef.norm(dim=-1)
        lon = torch.atan2(y, x)
        lat_gc = torch.atan2(zc, rxy)
        s0 = zc.abs()
        zcc = EC * s0
        c0 = EC * rxy
        c02, s02 = c0 * c0, s0 * s0
        a02 = c02 + s02
        a0 = torch.sqrt(a02)
        a03 = a02 * a0
        s1 = zcc * a03 + C_EARTH * s02 * s0
        c1 = rxy * a03 - C_EARTH * c02 * c0
        cs0c0 = C_EARTH * c0 * s0
        b0 = 1.5 * cs0c0 * ((rxy * s0 - zcc * c0) * a0 - cs0c0)
        s1 = s1 * a03 - b0 * s0
        cc = EC * (c1 * a03 - b0 * c0)
        sgn = torch.where(zc >= 0, 1.0, -1.0).to(self.dtype)
        lat = sgn * torch.atan(s1 / cc)
        norm = torch.sqrt(s1 * s1 + cc * cc)
        cos_lat, sin_lat = cc / norm, sgn * s1 / norm
        slr = A_EARTH * EC / torch.sqrt(1.0 - E2 * torch.cos(lat_gc) ** 2)
        alt = radius - slr
        cl, sl = torch.cos(lon), torch.sin(lon)
        Tec2l = torch.stack((torch.stack((-cl * sin_lat, -sl * sin_lat, cos_lat), -1),
                             torch.stack((-sl, cl, torch.zeros_like(cl)), -1),
                             torch.stack((-cl * cos_lat, -sl * cos_lat, -sin_lat), -1)), -2)
        return dict(lon=lon, lat=lat, lat_gc=lat_gc, alt=alt, radius=radius, Tec2l=Tec2l)

    def _Ti2ec(self, epa):
        c, s = torch.cos(epa), torch.sin(epa)
        o, z = torch.ones_like(c), torch.zeros_like(c)
        return torch.stack((torch.stack((c, s, z), -1), torch.stack((-s, c, z), -1), torch.stack((z, z, o), -1)), -2)

    def _gravity_j2(self, r_ecef, lat_gc):
        r = r_ecef.norm(dim=-1)
        sl = torch.sin(lat_gc)
        pre = 1.5 * J2 * (A_EARTH / r) ** 2
        gm = GM / (r * r)
        k_xy = -gm * (1.0 + pre * (1.0 - 5.0 * sl * sl)) / r
        k_z = -gm * (1.0 + pre * (3.0 - 5.0 * sl * sl)) / r
        return torch.stack((k_xy * r_ecef[:, 0], k_xy * r_ecef[:, 1], k_z * r_ecef[:, 2]), -1)

    def _struct_to_body(self, xyz, cg):
        d = (xyz - cg) / 12.0
        return torch.stack((-d[..., 0], d[..., 1], -d[..., 2]), -1)

    # ------------------------------------------------------------------ initial conditions (FGInitialCondition + FGPropagate::SetInitialState + RunIC)
    def reset(self, mask, lat, lon, alt, phi, theta, psi, u, v, w, p=None, q=None, r=None):
        """Start the masked aircraft: geodetic latitude, longitude (rad), altitude ASL (ft), Euler angles (rad), body
        velocities (ft/s) and body rates (rad/s, relative to the Earth). Tensors of length mask.sum()."""
        idx = mask.nonzero().squeeze(-1)
        k = len(idx)
        if k == 0:
            return
        f = lambda x: (x if torch.is_tensor(x) else torch.full((k,), float(x))).to(self.device, self.dtype)
        lat, lon, alt, phi, theta, psi, u, v, w = map(f, (lat, lon, alt, phi, theta, psi, u, v, w))
        p, q, r = (f(0.0 if x is None else x) for x in (p, q, r))
        # position: geodetic latitude kept, the height along the normal adjusted until radius - sea-level radius = alt
        h = alt.clone()
        for _ in range(6):
            sl, cl = torch.sin(lat), torch.cos(lat)
            RN = A_EARTH / torch.sqrt(1.0 - E2 * sl * sl)
            ecef = torch.stack(((RN + h) * cl * torch.cos(lon), (RN + h) * cl * torch.sin(lon), ((1 - E2) * RN + h) * sl), -1)
            h = h + (alt - self._location(ecef)['alt'])
        L = self._location(ecef)
        epa = torch.zeros(k, dtype=self.dtype, device=self.device)
        Ti2ec = self._Ti2ec(epa)
        Tec2i = Ti2ec.transpose(1, 2)
        r_i = mv(Tec2i, ecef)
        Ti2l = L['Tec2l'] @ Ti2ec
        Tl2b = euler_to_T(phi, theta, psi)
        Ti2b = Tl2b @ Ti2l
        quat = T_to_quat(Ti2b)
        uvw = torch.stack((u, v, w), -1)
        pqr = torch.stack((p, q, r), -1)
        omega = self.omega.expand(k, 3)
        pqri = pqr + mv(Ti2b, omega)
        v_i = mv(Ti2b.transpose(1, 2), uvw) + cross(omega, r_i)
        self.q[idx], self.pqri[idx], self.r_i[idx], self.v_i[idx], self.epa[idx] = quat, pqri, r_i, v_i, epa
        self.tanks[idx] = self.tank_init
        self.n2[idx] = self.idle_n2
        self.fuel_flow[idx] = self.idle_ff
        self.augmenting[idx] = False
        self.starved[idx] = False
        # LAG makes a new FGFDMExec for every episode: no accelerations from a previous run. FGAuxiliary's n-pilot in
        # the first RunIC pass (which the pitch FBW reads in the second) is computed from these; left over from the
        # last fight they set a different elevator at the start (0.20 vs JSBSim's 0.15 deg) and 1e-4 ft/s.
        self.pqridot[idx], self.uvwidot[idx], self.body_accel[idx], self.uvwdot[idx] = 0.0, 0.0, 0.0, 0.0
        self.cg_last[idx] = 0.0
        self.alive[idx] = True
        for key in list(self.bus.keys()):
            self.bus[key] = self.bus[key].clone()
            self.bus[key][idx] = 0.0
        for _, comps in self.channels:
            for c in comps:
                if isinstance(c, Kinematic) and c.state is not None:
                    c.state[idx] = 0.0
                if isinstance(c, PID) and c.prev is not None:
                    c.prev[idx] = 0.0
                    c.integral[idx] = 0.0
        # RunIC: every model evaluated with integration suspended, then the derivative histories start from it.
        # JSBSim starts the f16 with its gear down and LAG raises it only after run_ic, so the first integration step
        # uses accelerations with the gear down (2,100 lb more drag at 25,000 ft).
        # FGFDMExec::RunIC runs every model twice (once in Initialize, once more itself).
        # RunIC evaluates every model for the aircraft being started only (LAG starts each in its own FGFDMExec): the
        # others' flight control, auxiliary values and accelerations must not move. Before this, a fight restarting
        # anywhere in the batch gave every other aircraft two extra FCS steps (actuators, integrators) and
        # recomputed values. Snapshot everything per aircraft and put the others back afterwards.
        others = None if bool(mask.all()) else self._snapshot()
        self.gear[idx] = 1.0 if self.ic_gear_down else 0.0
        self._evaluate(idx_mask=mask, ic=True)
        # FGPropagate is the first model of a run, so its inputs are loaded from the previous pass: the derivative
        # histories FGPropagate::InitializeDerivatives starts after RunIC hold the FIRST pass's accelerations
        pqridot1, uvwidot1 = self.pqridot[idx].clone(), self.uvwidot[idx].clone()
        self._evaluate(idx_mask=mask, ic=True)
        self.gear[idx] = 0.0
        self.qdot_hist[idx] = self._qdot(self.q[idx], self.pqri[idx])
        self.pqridot_hist[idx] = pqridot1
        self.vi_hist[:, idx] = self.v_i[idx]
        self.uvwidot_hist[:, idx] = uvwidot1
        if others is not None:
            self._restore(others, mask)

    def _per_aircraft(self):
        """(container, key, tensor, row dim) of every per-aircraft tensor: attributes, the bus, FCS component states."""
        n = self.n
        out = []
        def add(cont, key, v):
            if torch.is_tensor(v) and v.dim() >= 1:
                if v.shape[0] == n:
                    out.append((cont, key, v, 0))
                elif v.dim() >= 2 and v.shape[1] == n and v.shape[0] <= 3:
                    out.append((cont, key, v, 1))
        for k, v in list(vars(self).items()):
            if k in ('bus', 'channels'):
                continue
            if isinstance(v, dict):
                for kk, vv in v.items():
                    add(v, kk, vv)
            elif isinstance(v, tuple) and all(torch.is_tensor(x) for x in v):
                for j, x in enumerate(v):
                    add((self, k, j), None, x)
            else:
                add(self, k, v)
        for k, v in self.bus.items():
            add(self.bus, k, v)
        for _, comps in self.channels:
            for c in comps:
                for a in ('state', 'prev', 'integral'):
                    add(c, a, getattr(c, a, None))
        return out

    def _snapshot(self):
        return [(cont, key, v.clone(), d) for cont, key, v, d in self._per_aircraft()]

    def _restore(self, snap, mask):
        """Put back the rows not in mask."""
        for cont, key, old, d in snap:
            if isinstance(cont, tuple):                      # an element of a tuple attribute
                obj, name, j = cont
                tup = list(getattr(obj, name))
                cur = tup[j]
            elif isinstance(cont, dict):
                cur = dict.get(cont, key)                     # not Bus.get, which invents missing properties
            else:
                cur = getattr(cont, key)
            if not torch.is_tensor(cur) or cur.shape != old.shape:
                continue
            shape = [1] * cur.dim()
            shape[d] = -1
            new = torch.where(mask.view(shape), cur, old)
            if isinstance(cont, tuple):
                tup[j] = new
                setattr(obj, name, tuple(tup))
            elif isinstance(cont, dict):
                cont[key] = new
            else:
                setattr(cont, key, new)

    @staticmethod
    def _qdot(q, w):
        q0, q1, q2, q3 = q.unbind(-1)
        p, qq, r = w.unbind(-1)
        return torch.stack((-0.5 * (q1 * p + q2 * qq + q3 * r), 0.5 * (q0 * p - q3 * qq + q2 * r),
                            0.5 * (q3 * p + q0 * qq - q1 * r), 0.5 * (-q2 * p + q1 * qq + q0 * r)), -1)

    # ------------------------------------------------------------------ one JSBSim run()
    def step(self):
        a = self.alive[:, None]
        dt = self.dt
        # FGPropagate::Run: quaternion (rect Euler on last step's qdot), inertial rates (rect), position (AB3), velocity (AB2)
        q = self.q + dt * self.qdot_hist
        # FGQuaternion::Normalize leaves a quaternion whose norm is within 1e-10 of 1 as it is (and GetT doesn't
        # normalise): the body axes then carry that scale, up to 2e-10 of the body velocity
        qn = q.norm(dim=-1, keepdim=True)
        q = torch.where((qn - 1.0).abs() < 1e-10, q, q / qn)
        pqri = self.pqri + dt * self.pqridot
        vi_hist = torch.stack((self.v_i, self.vi_hist[0], self.vi_hist[1]))
        r_i = self.r_i + dt / 12.0 * (23.0 * vi_hist[0] - 16.0 * vi_hist[1] + 5.0 * vi_hist[2])
        uvwidot_hist = torch.stack((self.uvwidot, self.uvwidot_hist[0]))
        v_i = self.v_i + dt * (1.5 * uvwidot_hist[0] - 0.5 * uvwidot_hist[1])
        self.q = torch.where(a, q, self.q)
        self.pqri = torch.where(a, pqri, self.pqri)
        self.r_i = torch.where(a, r_i, self.r_i)
        self.v_i = torch.where(a, v_i, self.v_i)
        self.vi_hist = torch.where(a[None], vi_hist, self.vi_hist)
        self.uvwidot_hist = torch.where(a[None], uvwidot_hist, self.uvwidot_hist)
        self.epa = torch.where(self.alive, self.epa + OMEGA * dt, self.epa)
        self._evaluate(idx_mask=self.alive)
        self.qdot_hist = torch.where(a, self._qdot(self.q, self.pqri), self.qdot_hist)

    def _evaluate(self, idx_mask, ic=False):
        """Everything after the integration in FGFDMExec::Run, for all aircraft (frozen ones keep their values)."""
        bus = self.bus
        n = self.n
        Ti2ec = self._Ti2ec(self.epa)
        Tec2i = Ti2ec.transpose(1, 2)
        ecef = mv(Ti2ec, self.r_i)
        L = self._location(ecef)
        Ti2l = L['Tec2l'] @ Ti2ec
        Ti2b = quat_to_T(self.q)
        Tb2i = Ti2b.transpose(1, 2)
        Tl2b = Ti2b @ Ti2l.transpose(1, 2)
        Tb2l = Tl2b.transpose(1, 2)
        Tec2b = Ti2b @ Tec2i
        omega = self.omega.expand(n, 3)
        uvw = mv(Ti2b, self.v_i - cross(omega, self.r_i))
        pqr = self.pqri - mv(Ti2b, omega)
        vel_ned = mv(Tb2l, uvw)
        phi, theta, psi = euler_from_T(Tl2b)
        self.uvw, self.pqr, self.vel_ned, self.loc = uvw, pqr, vel_ned, L
        self.euler = (phi, theta, psi)
        bus['attitude/phi-rad'] = bus['attitude/roll-rad'] = phi
        bus['attitude/theta-rad'] = bus['attitude/pitch-rad'] = theta
        bus['attitude/psi-rad'] = psi
        bus['velocities/p-rad_sec'], bus['velocities/q-rad_sec'], bus['velocities/r-rad_sec'] = pqr.unbind(-1)
        # tied to FGPropagate, so already this step's values when the flight control reads them
        bus['velocities/u-fps'], bus['velocities/v-fps'], bus['velocities/w-fps'] = uvw.unbind(-1)
        # FGInertial, atmosphere
        grav = self._gravity_j2(ecef, L['lat_gc'])
        alt = L['alt']
        if self.atmosphere == 'table':
            i = (torch.searchsorted(self.atm_alt, alt.contiguous(), right=True) - 1).clamp(0, len(self.atm_alt) - 2)
            fr = (alt - self.atm_alt[i]) / (self.atm_alt[i + 1] - self.atm_alt[i])
            atm = {k: tab[i] + fr * (tab[i + 1] - tab[i]) for k, tab in self.atm.items()}
        else:
            atm = self._std_atmosphere(alt)
        bus['atmosphere/density-altitude'] = alt
        # FCS (systems): reads the auxiliary values of the previous step, which are still on the bus
        bus['gear/gear-cmd-norm'] = self.gear
        bus['gear/gear-pos-norm'] = self.gear
        for _, comps in self.channels:
            for c in comps:
                c.run(bus)
        # FGMassBalance (with the tank contents before this step's fuel burn)
        w_tanks = self.tanks.sum(-1)
        weight = self.empty_w + w_tanks + sum(wt for wt, _ in self.points)
        moment = self.empty_w * self.empty_cg + self.tanks @ self.tank_loc
        for wt, pos in self.points:
            moment = moment + wt * pos
        cg = moment / weight[:, None]
        mass = weight * LB2SLUG
        J = self.base_J.expand(n, 3, 3).clone()
        def point_J(slugs, pos, about=None):
            v = self._struct_to_body(pos, cg if about is None else about)
            x, y, z = v.unbind(-1)
            s = slugs[:, None, None] if torch.is_tensor(slugs) else slugs
            return s * torch.stack((torch.stack((y * y + z * z, -x * y, -x * z), -1),
                                    torch.stack((-x * y, x * x + z * z, -y * z), -1),
                                    torch.stack((-x * z, -y * z, x * x + y * y), -1)), -2)
        lb2slug = LB2SLUG
        J = J + point_J(self.empty_w * lb2slug, self.empty_cg.expand(n, 3))
        for wt, pos in self.points:
            J = J + point_J(wt * lb2slug, pos.expand(n, 3))
        # FGPropulsion::CalculateTankInertias runs in LoadInputs before FGMassBalance::Run, so the tanks' parallel-axis
        # terms are about the CG of the last evaluation (the structural origin in the first RunIC pass of a new
        # FGFDMExec: there Iyy is ~1/3 larger and the IC's n-pilot differs)
        for k in range(self.tank_loc.shape[0]):
            J = J + point_J(self.tanks[:, k] * lb2slug, self.tank_loc[k].expand(n, 3), about=self.cg_last)
        self.cg_last = torch.where(idx_mask[:, None], cg, self.cg_last)
        Jinv = torch.linalg.inv_ex(J)[0]        # inv() without its singularity check, which waits on the GPU (same kernel)
        # FGAuxiliary
        u, v, w = uvw.unbind(-1)
        mUW = u * u + w * w
        vt = torch.sqrt(mUW + v * v)
        alpha = torch.atan2(w, u)
        beta = torch.atan2(v, torch.sqrt(mUW))
        qbar = 0.5 * atm['rho'] * vt * vt
        mach = vt / atm['a']
        # FGJSBBase::VcalibratedFromMach: total pressure isentropic below Mach 1, the Rayleigh pitot formula (normal
        # shock) above; the calibrated Mach from it, iterated (AFFTC eq. 4.17) when it comes out above 1
        P = atm['P']
        m_sup = torch.clamp(mach, min=1.0)
        pt = torch.where(mach < 1, P * ((1 + 0.2 * mach * mach) ** 3.5),
                         P * 166.92158009316827 * m_sup ** 7.0 / (7 * m_sup * m_sup - 1) ** 2.5)
        qc = pt - P
        A = qc / STD_SL_PRESSURE + 1
        Mc = torch.sqrt(5.0 * (A ** (1. / 3.5) - 1))
        if GRAPH_SAFE[0] or bool((Mc > 1.0).any()):       # computed for all and selected by torch.where: same result
            Mi = Mc
            for _ in range(10):
                Mi = 0.8812848543473311 * torch.sqrt(A * (1 - 1.0 / (7.0 * Mi * Mi)) ** 2.5)
            Mc = torch.where(Mc > 1.0, Mi, Mc)
        vcas = self.a_sl * Mc
        eye = self._struct_to_body(self.eye.expand(n, 3), cg)
        pilot = self.body_accel + cross(self.pqridot, eye) + cross(self.pqri, cross(self.pqri, eye))
        pilot_n = pilot / G_STD
        bus['aero/alpha-rad'], bus['aero/beta-rad'] = alpha, beta
        bus['aero/alpha-deg'] = alpha * 180 / math.pi
        bus['velocities/vt-fps'], bus['velocities/mach'], bus['aero/qbar-psf'] = vt, mach, qbar
        bus['velocities/p-aero-rad_sec'], bus['velocities/q-aero-rad_sec'], bus['velocities/r-aero-rad_sec'] = pqr.unbind(-1)
        # JSBSim's knots: fpstokts = 1 / ktstofps with ktstofps = 1.68781 exactly (FGJSBBase). The exact 1.6878098...
        # used here before was 8.5e-8 off, enough to move the 250 kt switch of the trailing-edge flap between the two
        bus['velocities/vc-kts'] = vcas * (1.0 / 1.68781)
        bus['velocities/vc-fps'] = vcas          # JSBSim's vc-fps (LAG's HeadingTask observes it, as vc-mps)
        bus['velocities/vg-fps'] = torch.sqrt(vel_ned[:, 0] ** 2 + vel_ned[:, 1] ** 2)
        bus['accelerations/n-pilot-x-norm'], bus['accelerations/n-pilot-y-norm'], bus['accelerations/n-pilot-z-norm'] = pilot_n.unbind(-1)
        bus['aero/bi2vel'] = self.b / (2 * vt)
        bus['aero/ci2vel'] = self.cbar / (2 * vt)
        # FGAuxiliary: hoverbmac = (DistanceAGL - (Tb2l * RPBody)_z) / wingspan, the aero reference point's height (terrain
        # at 0); only the ground-effect tables read it, which are flat above about one wingspan
        rp_body = self._struct_to_body(self.rp.expand(n, 3), cg)
        bus['aero/h_b-mac-ft'] = (alt - mv(Tb2l, rp_body)[:, 2]) / self.b
        bus['metrics/Sw-sqft'] = torch.full_like(alt, self.S)
        bus['metrics/bw-ft'] = torch.full_like(alt, self.b)
        bus['metrics/cbarw-ft'] = torch.full_like(alt, self.cbar)
        # FGPropulsion: FGTurbine with augmentation method 2, fuel from the two internal tanks
        pos = bus.get('fcs/throttle-pos-norm')
        augment = (pos - 1.0).clamp(min=0.0)
        tpos = pos - augment
        n2_factor = self.max_n2 - self.idle_n2
        dens_ratio = atm['rho'] / self.rho_sl
        dt = 0.0 if ic else self.dt
        if not ic:
            n2_target = self.idle_n2 + tpos * n2_factor
            n2_norm_prev = (self.n2 - self.idle_n2) / n2_factor
            nn = (n2_norm_prev + 0.1).clamp(max=1.0)
            spool = lambda delay: delay / (1 + 3 * (1 - nn) ** 3 + (1 - dens_ratio))
            n2 = torch.where(self.n2 > n2_target, torch.maximum(self.n2 - dt * spool(self.n2_down_delay), n2_target),
                             torch.minimum(self.n2 + dt * spool(self.n2_up_delay), n2_target))
            # FGTurbine::Off (phase tpOff while Starved): N2 = Seek(N2, qbar / 15, N2 / 2 + 0.1, N2 / N2_spindown)
            n2_off = self._seek(self.n2, bus['aero/qbar-psf'] / 15.0, self.n2 / 2.0 + 0.1, self.n2 / self.n2_spindown, dt)
            n2 = torch.where(self.starved, n2_off, n2)
            self.n2 = torch.where(idx_mask, n2, self.n2)
        bus['atmosphere/density-altitude'] = alt
        idle_t = self.mil_thrust * self.eng_tables['IdleThrust'](bus)
        mil_t = (self.mil_thrust - idle_t) * self.eng_tables['MilThrust'](bus)
        n2_norm = (self.n2 - self.idle_n2) / n2_factor
        thrust = idle_t + mil_t * n2_norm * n2_norm
        tsfc = self.tsfc * torch.sqrt(atm['T'] / 389.7) * (0.84 + (1 - n2_norm) ** 2)
        if not ic:
            # the dry fuel-flow update runs only if the engine was not in afterburner on the last step
            ff = torch.where(self.augmenting, self.fuel_flow,
                             self._seek(self.fuel_flow, thrust * tsfc, 1000.0, 10000.0, dt).clamp(min=self.idle_ff))
            thrust_aug = thrust + (self.max_thrust * self.eng_tables['AugThrust'](bus) - thrust) * augment
            on = augment > 0
            ff = torch.where(on, self._seek(ff, thrust_aug * self.atsfc, 5000.0, 10000.0, dt), ff)
            thrust = torch.where(on, thrust_aug, thrust)
            # Off(): no thrust, no augmentation, FuelFlow = Seek(FuelFlow, 0, 1000, 10000)
            off = self.starved
            thrust = torch.where(off, torch.zeros_like(thrust), thrust)
            ff = torch.where(off, self._seek(self.fuel_flow, torch.zeros_like(ff), 1000.0, 10000.0, dt), ff)
            on = on & ~off
            self.fuel_flow = torch.where(idx_mask, ff, self.fuel_flow)
            self.augmenting = torch.where(idx_mask, on, self.augmenting)
            # FGPropulsion::ConsumeFuel: Starved when no tank has fuel (unusable 0), judged before this step's drain;
            # a starved engine drains nothing
            burn = self.fuel_flow / 3600.0 * dt
            feeding = self.tanks > 0.0
            self.starved = torch.where(idx_mask, ~feeding.any(-1), self.starved)
            n_feed = feeding.sum(-1).clamp(min=1)
            self.tanks = torch.where(idx_mask[:, None] & feeding, (self.tanks - (burn / n_feed)[:, None]).clamp(min=0.0), self.tanks)
        else:
            # FGPropulsion::GetSteadyState, which LAG calls after run_ic: the engine is run at 0.5 s steps until the
            # thrust settles, so the dry fuel flow starts at thrust x TSFC (at least idle), not at idle (the first
            # steps then burn the same fuel as JSBSim: weight and CG, hence the moments, agree)
            self.fuel_flow = torch.where(idx_mask, (thrust * tsfc).clamp(min=self.idle_ff), self.fuel_flow)
            thrust = thrust + (self.max_thrust * self.eng_tables['AugThrust'](bus) - thrust) * augment
        self.thrust = thrust
        bus['propulsion/engine/thrust-lbs'] = thrust
        f_prop = torch.stack((thrust, torch.zeros_like(thrust), torch.zeros_like(thrust)), -1)
        m_prop = cross(self._struct_to_body(self.thruster_loc.expand(n, 3), cg), f_prop)
        # FGAerodynamics: pre-functions, wind-axis forces, body moments about the reference point, moved to the CG
        for name, fn in self.pre_functions:
            bus[name] = fn(bus)
        D = sum(fn(bus) for fn in self.axes['DRAG'])
        Y = sum(fn(bus) for fn in self.axes['SIDE'])
        Lf = sum(fn(bus) for fn in self.axes['LIFT'])
        ca, sa, cb, sb = torch.cos(alpha), torch.sin(alpha), torch.cos(beta), torch.sin(beta)
        fw = torch.stack((-D, Y, -Lf), -1)
        Tw2b = torch.stack((torch.stack((ca * cb, -ca * sb, -sa), -1), torch.stack((sb, cb, torch.zeros_like(cb)), -1),
                            torch.stack((sa * cb, -sa * sb, ca), -1)), -2)
        f_aero = mv(Tw2b, fw)
        m_mrc = torch.stack((sum(fn(bus) for fn in self.axes['ROLL']), sum(fn(bus) for fn in self.axes['PITCH']),
                             sum(fn(bus) for fn in self.axes['YAW'])), -1)
        m_aero = m_mrc + cross(self._struct_to_body(self.rp.expand(n, 3), cg), f_aero)
        bus['forces/fbx-aero-lbs'], bus['forces/fby-aero-lbs'], bus['forces/fbz-aero-lbs'] = f_aero.unbind(-1)
        bus['moments/l-aero-lbsft'], bus['moments/m-aero-lbsft'], bus['moments/n-aero-lbsft'] = m_aero.unbind(-1)
        force, moment_tot = f_aero + f_prop, m_aero + m_prop
        # FGAccelerations
        pqridot = mv(Jinv, moment_tot - cross(self.pqri, mv(J, self.pqri)))
        body_accel = force / mass[:, None]
        omega_b = mv(Ti2b, omega)
        uvwdot = body_accel - cross(pqr + 2.0 * omega_b, uvw) - mv(Ti2b, cross(omega, cross(omega, self.r_i)))
        uvwdot = uvwdot + mv(Tec2b, grav)
        uvwidot = mv(Tb2i, body_accel) + mv(Tec2i, grav)
        keep = idx_mask[:, None]
        self.pqridot = torch.where(keep, pqridot, self.pqridot)
        self.body_accel = torch.where(keep, body_accel, self.body_accel)
        self.uvwdot = torch.where(keep, uvwdot, self.uvwdot)
        self.uvwidot = torch.where(keep, uvwidot, self.uvwidot)
        self.mass, self.weight, self.cg = mass, weight, cg

    @staticmethod
    def _seek(var, target, accel, decel, dt):
        return torch.where(var > target, torch.maximum(var - dt * decel, target),
                           torch.where(var < target, torch.minimum(var + dt * accel, target), var))


# ---------------------------------------------------------------------------------------------- BVREnv interface
FT = 0.3048
LAG_ORIGIN = (120.0, 60.0, 0.0)          # longitude, latitude (deg), altitude (m) of LAG's battle-field centre


class LAGF16Model:
    """
    LAGF16 behind F16Model's interface, like JSBSimF16Model (the same aircraft in JSBSim itself), so BVREnv and
    F16FlightControl run on it unchanged, on the GPU. Positions are north/east of LAG's battle-field centre on its
    tangent plane (as pymap3d's geodetic2ned, which JSBSimF16Model uses) and altitude ASL; controls come in F16Model's
    normalised form and go through the same bridge_commands as on JSBSim.
    """

    def __init__(self, config, n, device='cuda:0', random_seed=None):
        from models.jsbsim_f16_model import bridge_commands
        self._bridge = bridge_commands
        self.config, self.n, self.device = config, n, torch.device(device)
        # fuel_tanks_lbs: starting fuel per tank, e.g. [3486, 3486] = the F-16's full internal fuel (6,972 lb) instead of
        # LAG's 1,500 + 1,500. Off by default, so existing configs are unchanged.
        self.sim = LAGF16(n, device, tank_contents=getattr(config, 'fuel_tanks_lbs', None))
        # cuda_graph: replay the whole sim step as one CUDA Graph (lag_f16_graph.py; same numbers, fewer launches)
        if getattr(config, 'cuda_graph', False) and self.device.type == 'cuda':    # (on the CPU there is nothing to capture)
            from .lag_f16_graph import GraphStep
            self._sim_step = GraphStep(self.sim)
        else:
            self._sim_step = self.sim.step
        self.dt = SIM_DT
        self.num_states, self.num_controls = 12, 5
        self.throttle_max = getattr(config, 'throttle_max', 0.9)
        if getattr(config, 'gear_down', False):
            raise NotImplementedError('LAGF16Model flies with the gear up, as LAG now does')
        self.u_min = torch.tensor([1000.0, -25.0, -21.5, -30.0], device=self.device)
        self.u_max = torch.tensor([19000.0, 25.0, 21.5, 30.0], device=self.device)
        self.u_rate = torch.tensor([10000.0, 60.0, 80.0, 120.0], device=self.device)
        z = lambda *shape: torch.zeros(shape, device=self.device)
        self.s, self.u = z(n, 12), z(n, 5)
        self.recent_s, self.recent_u = z(n, 12), z(n, 5)
        self.vel, self.accel = z(n, 3), z(n)
        self.active = torch.ones(n, dtype=torch.bool, device=self.device)
        self.failed = torch.zeros(n, dtype=torch.bool, device=self.device)
        lon0, lat0, _ = LAG_ORIGIN
        self.lat0, self.lon0 = math.radians(lat0), math.radians(lon0)
        self.ecef0 = self._ecef(torch.tensor([self.lat0], dtype=torch.float64, device=self.device),
                                torch.tensor([self.lon0], dtype=torch.float64, device=self.device),
                                torch.zeros(1, dtype=torch.float64, device=self.device))[0]
        sl, cl, so, co = math.sin(self.lat0), math.cos(self.lat0), math.sin(self.lon0), math.cos(self.lon0)
        self.R_ned = torch.tensor([[-sl * co, -sl * so, cl], [-so, co, 0.0], [-cl * co, -cl * so, -sl]], dtype=torch.float64, device=self.device)

    @staticmethod
    def _ecef(lat, lon, h_ft):
        """WGS84 geodetic (rad, rad, ft above the ellipsoid) to ECEF ft."""
        sl, cl = torch.sin(lat), torch.cos(lat)
        RN = A_EARTH / torch.sqrt(1.0 - E2 * sl * sl)
        return torch.stack(((RN + h_ft) * cl * torch.cos(lon), (RN + h_ft) * cl * torch.sin(lon), ((1 - E2) * RN + h_ft) * sl), -1)

    def set_state(self, rows, s, u):
        """Start the masked aircraft from NeuralPlane states s (k, 12); the engine starts at idle as in LAG."""
        s = s.to(self.device, torch.float64)
        # north/east on LAG's tangent plane at zero down -> latitude and longitude (pymap3d.ned2geodetic)
        ned = torch.stack((s[:, 0] * 1.0, s[:, 1] * 1.0, torch.zeros_like(s[:, 0])), -1)
        ecef = self.ecef0 + ned @ self.R_ned
        loc = self.sim._location(ecef)
        vt, alpha, beta = s[:, 6], s[:, 7], s[:, 8]
        self.sim.reset(rows, loc['lat'], loc['lon'], s[:, 2], s[:, 3], s[:, 4], s[:, 5],
                       vt * torch.cos(alpha) * torch.cos(beta), vt * torch.sin(beta), vt * torch.sin(alpha) * torch.cos(beta),
                       s[:, 9], s[:, 10], s[:, 11])
        bus = self.sim.bus
        for key in ('fcs/fbw-override',):
            v = bus.get(key).clone() if key in bus else torch.zeros(self.n, dtype=torch.float64, device=self.device)
            v[rows] = 1.0
            bus[key] = v
        self.failed[rows] = False
        self.active[rows] = True
        self._read(rows, first=True)
        self.recent_s[rows], self.recent_u[rows] = self.s[rows], self.u[rows]

    def _read(self, rows=None, first=False):
        sim, bus = self.sim, self.sim.bus
        L = sim.loc
        ecef = self._ecef(L['lat'], L['lon'], L['alt'])           # as pymap3d with the altitude ASL as height
        ned = (ecef - self.ecef0) @ self.R_ned.T
        phi, theta, psi = sim.euler
        psi = torch.atan2(torch.sin(psi), torch.cos(psi))
        u, v, w = sim.uvw.unbind(-1)
        vt = torch.sqrt(u * u + v * v + w * w)
        alpha, beta = torch.atan2(w, u), torch.atan2(v, torch.sqrt(u * u + w * w))
        s64 = torch.stack((ned[:, 0], ned[:, 1], L['alt'], phi, theta, psi, vt, alpha, beta, *sim.pqr.unbind(-1)), -1)
        s = s64.float()
        vel = torch.stack((sim.vel_ned[:, 0], sim.vel_ned[:, 1], -sim.vel_ned[:, 2]), -1).float()
        deg = 180.0 / math.pi
        uu = torch.stack((sim.thrust, bus.get('fcs/elevator-pos-rad') * deg, -bus.get('fcs/left-aileron-pos-rad') * deg,
                          bus.get('fcs/rudder-pos-rad') * deg, bus.get('fcs/lef-pos-deg')), -1).float()
        accel = (vel - self.vel).norm(dim=-1) / self.dt
        if rows is None:
            rows = torch.ones(self.n, dtype=torch.bool, device=self.device)
        r = rows[:, None]
        self.s = torch.where(r, s, self.s)
        # float64 copy for a controller that wants it (F16FlightControl measure_float64)
        self.s64 = s64 if getattr(self, 's64', None) is None else torch.where(r, s64, self.s64)
        self.u = torch.where(r, uu, self.u)
        self.accel = torch.where(rows, torch.zeros_like(accel) if first else accel, self.accel)
        self.vel = torch.where(r, vel, self.vel)

    def update(self, action):
        """One 1/60 s step. action: (n, 4) normalised [thrust, elevator, aileron, rudder], as for F16Model."""
        cmd = (self.u_min + (action.clamp(-1, 1) + 1) / 2 * (self.u_max - self.u_min)).double()
        self.recent_s, self.recent_u = self.s.clone(), self.u.clone()
        bus = self.sim.bus
        mach = bus.get('velocities/mach')
        damper = bus.get('fcs/yaw-rate-norm') + bus.get('fcs/yaw-load-norm')
        for name, value in self._bridge(cmd, mach, damper, self.throttle_max).items():
            bus[name] = value
        self.sim.alive = self.active & ~self.failed
        self._sim_step()
        self._read()
        self.failed = self.failed | ~torch.isfinite(self.s).all(dim=1)

    # ------------------------------------------------------------------ what BVREnv and the probes read
    def get_acceleration(self):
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
        return self.sim.bus.get(name).float()
