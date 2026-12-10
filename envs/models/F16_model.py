import os
import sys
import torch
from torchdiffeq import odeint_adjoint as odeint
sys.path.append(os.path.dirname(os.path.realpath(__file__)))
from model_base import BaseModel
from F16.F16_dynamics import F16Dynamics
from F16.F100_engine import F100Engine


class F16Model(BaseModel):
    def __init__(self, config, n, device, random_seed):
        super().__init__(config, n, device, random_seed)
        self.num_states = getattr(self.config, 'num_states', 12)
        self.num_controls = getattr(self.config, 'num_controls', 5)
        self.dt = getattr(self.config, 'dt', 0.02)
        self.solver = getattr(self.config, 'solver', 'euler')
        self.airspeed = getattr(self.config, 'airspeed', 0)

        self.s = torch.zeros((self.n, self.num_states), device=self.device)  # state
        self.recent_s = torch.zeros((self.n, self.num_states), device=self.device)  # recent state
        self.u = torch.zeros((self.n, self.num_controls), device=self.device) # control
        self.recent_u = torch.zeros((self.n, self.num_controls), device=self.device)  # recent control

        # init parameters
        self.max_altitude = getattr(self.config, 'max_altitude', 20000)
        self.min_altitude = getattr(self.config, 'min_altitude', 19000)
        self.max_vt = getattr(self.config, 'max_vt', 1200)
        self.min_vt = getattr(self.config, 'min_vt', 1000)
        self.init_state = self.config.init_state

        # actuator limits of the Stevens & Lewis / nlplant F16 model, order: T(lbs), el, ail, rud (deg)
        self.realistic_actuators = getattr(self.config, 'realistic_actuators', False)
        self.u_min = torch.tensor([1000.0, -25.0, -21.5, -30.0], device=self.device)
        self.u_max = torch.tensor([19000.0, 25.0, 21.5, 30.0], device=self.device)
        self.u_rate = torch.tensor([10000.0, 60.0, 80.0, 120.0], device=self.device)  # per second

        self.dynamics = F16Dynamics(device)

        # optional: fly like LAG's JSBSim F-16 (renders/lag_transfer). Off unless the config asks for it.
        # engine_model: f100 = thrust from LAG's F100-PW-229 tables (idle to afterburner, lapse with altitude and
        #   Mach, spool), with the thrust command read as a throttle fraction; otherwise thrust is commanded directly.
        # aero_correction: a json of force-coefficient corrections fitted against JSBSim (envs/models/F16/lag_match/).
        self.engine = None
        # lef_schedule: lag = move the leading-edge flap the way LAG's JSBSim F-16 does (f16.xml, gear up): 25 deg above
        # 15 deg AoA, 15 deg above 5 deg AoA, -2 (held at 0 here, the aero data's limit) above Mach 0.9, else 0, at the
        # flap actuator's 16.7 deg/s. Otherwise the flap stays at 0 as before.
        self.lef_schedule = getattr(self.config, 'lef_schedule', None)
        self.lef = torch.zeros(n, device=self.device)
        if getattr(self.config, 'engine_model', 'nlplant') == 'f100':
            self.engine = F100Engine(n, device, throttle_max=getattr(self.config, 'throttle_max', 0.9))
        correction = getattr(self.config, 'aero_correction', None)
        if correction:
            import json
            path = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), correction)
            with open(path) as f:
                table = json.load(f)
            self.dynamics.aero_delta = {k: torch.tensor(table[k], dtype=torch.float32, device=self.device)
                                        for k in ('alpha', 'mach', 'dCx', 'dCz')}

    def set_state(self, rows, s, u):
        """Start the masked aircraft from states s (k, 12) and controls u (k, 5); the engine starts at idle."""
        self.s[rows], self.u[rows] = s, u
        self.lef[rows] = 0.0
        if self.engine is not None:
            self.engine.reset(rows)
            mach = self.dynamics.atmos(s[:, 2], s[:, 6])[0]
            self.u[rows, 0] = self.engine.limits(mach, s[:, 2])[0]
        self.recent_s[rows], self.recent_u[rows] = self.s[rows], self.u[rows]

    def reset(self, env):
        done = env.is_done.bool()
        bad_done = env.bad_done.bool()
        exceed_time_limit = env.exceed_time_limit.bool()
        reset = (done | bad_done) | exceed_time_limit
        size = torch.sum(reset)
        self.s[reset, :] = torch.zeros((size, self.num_states), device=self.device)  # state
        self.u[reset, :] = torch.zeros((size, self.num_controls), device=self.device)
        self.s[reset, 2] = torch.rand_like(self.s[reset, 2]) * (self.max_altitude - self.min_altitude) + self.min_altitude
        self.s[reset, 6] = torch.rand_like(self.s[reset, 6]) * (self.max_vt - self.min_vt) + self.min_vt
        self.u[reset, 0] = self.init_state['init_T']
        self.recent_s[reset] = self.s[reset]
        self.recent_u[reset] = self.u[reset]

    def get_extended_state(self):
        x = torch.hstack((self.s, self.u))
        return self.dynamics.nlplant(x)
    
    def update(self, action):
        action = torch.clamp(action, -1, 1)
        self.recent_u = self.u
        if self.realistic_actuators:
            self.u = self._rate_limited_controls(action)
        else:
            T = 0.9 * self.u[:, 0].reshape(-1, 1) + 0.1 * action[:, 0].reshape(-1, 1) * 0.225 * 76300 / 0.3048
            el = 0.9 * self.u[:, 1].reshape(-1, 1) + 0.1 * action[:, 1].reshape(-1, 1) * 45
            ail = 0.9 * self.u[:, 2].reshape(-1, 1) + 0.1 * action[:, 2].reshape(-1, 1) * 45
            rud = 0.9 * self.u[:, 3].reshape(-1, 1) + 0.1 * action[:, 3].reshape(-1, 1) * 45
            lef = torch.zeros((self.n, 1), device=self.device)
            self.u = torch.hstack((T, el))
            self.u = torch.hstack((self.u, ail))
            self.u = torch.hstack((self.u, rud))
            self.u = torch.hstack((self.u, lef))
        if self.engine is not None:
            mach = self.dynamics.atmos(self.s[:, 2], self.s[:, 6])[0]
            thrust = self.engine.step((action[:, 0] + 1) / 2, mach, self.s[:, 2], self.dt)
            self.u = torch.cat((thrust[:, None], self.u[:, 1:]), dim=1)
            # LAG's weight (20,630 lb at start, the model's own is 636.94 slug = 20,493 lb), lighter as the fuel burns
            self.dynamics.mass_scale = self.engine.mass_ratio * (20630.0 / (636.94 * 32.174))
        if self.lef_schedule == 'lag':
            alpha = self.s[:, 7] * 180 / torch.pi
            mach = self.dynamics.atmos(self.s[:, 2], self.s[:, 6])[0]
            target = torch.where(alpha > 15.0, torch.full_like(alpha, 25.0),
                                 torch.where(alpha > 5.0, torch.full_like(alpha, 15.0), torch.zeros_like(alpha)))
            target = torch.where((alpha <= 5.0) & (mach > 0.9), torch.zeros_like(alpha), target)
            step = 16.66 * self.dt
            self.lef = self.lef + (target - self.lef).clamp(-step, step)
            self.u = torch.cat((self.u[:, :4], self.lef[:, None]), dim=1)
        self.recent_s = self.s
        self.s = odeint(self.dynamics,
                        torch.hstack((self.s, self.u)),
                        torch.tensor([0., self.dt], device=self.device),
                        method=self.solver)[1, :, :self.num_states]

    def _rate_limited_controls(self, action):
        """
        Treat action in [-1, 1] as commanded position within the actuator range,
        and move each actuator toward it no faster than its rate limit.
        """
        cmd = self.u_min + (action + 1) / 2 * (self.u_max - self.u_min)
        max_step = self.u_rate * self.dt
        delta = torch.clamp(cmd - self.u[:, :4], -max_step, max_step)
        new_u = torch.clamp(self.u[:, :4] + delta, self.u_min, self.u_max)
        lef = torch.zeros((self.n, 1), device=self.device)
        return torch.hstack((new_u, lef))

    def get_state(self):
        return self.s
    
    def get_control(self):
        return self.u
    
    def get_position(self):
        return self.s[:, 0], self.s[:, 1], self.s[:, 2]
    
    def get_ground_speed(self):
        es = self.get_extended_state()
        return es[:, 0], es[:, 1]
    
    def get_climb_rate(self):
        es = self.get_extended_state()
        return es[:, 2]
    
    def get_posture(self):
        return self.s[:, 3], self.s[:, 4], self.s[:, 5]
    
    def get_euler_angular_velocity(self):
        es = self.get_extended_state()
        return es[:, 3], es[:, 4], es[:, 5]
    
    def get_vt(self):
        return self.s[:, 6]
    
    def get_TAS(self):
        return self.s[:, 6] + self.airspeed * torch.ones_like(self.s[:, 6])
    
    def get_EAS(self):
        TAS = self.get_TAS()
        EAS2TAS = self.get_EAS2TAS()
        EAS = TAS / EAS2TAS
        return EAS
    
    def get_AOA(self):
        return self.s[:, 7]
    
    def get_AOS(self):
        return self.s[:, 8]
    
    def get_angular_velocity(self):
        return self.s[:, 9], self.s[:, 10], self.s[:, 11]
    
    def get_thrust(self):
        return self.u[:, 0]
    
    def get_control_surface(self):
        return self.u[:, 1], self.u[:, 2], self.u[:, 3], self.u[:, 4]

    
    def get_velocity(self):
        # 根据飞行状态计算三轴速度
        sina = torch.sin(self.s[:, 7])
        cosa = torch.cos(self.s[:, 7])
        sinb = torch.sin(self.s[:, 8])
        cosb = torch.cos(self.s[:, 8])
        vel_u = self.s[:, 6] * cosb * cosa # x轴速度
        vel_v = self.s[:, 6] * sinb # y轴速度
        vel_w = self.s[:, 6] * cosb * sina # z轴速度
        return vel_u, vel_v, vel_w
    
    def get_acceleration(self):
        # 根据飞行状态计算三轴加速度
        xdot = self.get_extended_state()
        sina = torch.sin(self.s[:, 7])
        cosa = torch.cos(self.s[:, 7])
        sinb = torch.sin(self.s[:, 8])
        cosb = torch.cos(self.s[:, 8])
        vel_u = self.s[:, 6] * cosb * cosa # x轴速度
        vel_v = self.s[:, 6] * sinb # y轴速度
        vel_w = self.s[:, 6] * cosb * sina # z轴速度
        u_dot = cosb * cosa * xdot[:, 6] - self.s[:, 6] * sinb * cosa * xdot[:, 8] - self.s[:, 6] * cosb * sina * xdot[:, 7]
        v_dot = sinb * xdot[:, 6] + self.s[:, 6] * cosb * xdot[:, 8]
        w_dot = cosb * sina * xdot[:, 6] - self.s[:, 6] * sinb * sina * xdot[:, 8] + self.s[:, 6] * cosb * cosa * xdot[:, 7]
        ax = u_dot + self.s[:, 10] * vel_w - self.s[:, 11] * vel_v
        ay = v_dot + self.s[:, 11] * vel_u - self.s[:, 9] * vel_w
        az = w_dot + self.s[:, 9] * vel_v - self.s[:, 10] * vel_u
        return ax, ay, az
    
    def get_G(self):
        # 根据飞行状态计算过载
        nx_cg, ny_cg, nz_cg = self.get_accels()
        G = torch.sqrt(nx_cg ** 2 + ny_cg ** 2 + nz_cg ** 2)
        return G
    
    def get_EAS2TAS(self):
        # 根据高度计算EAS2TAS
        alt = self.s[:, 2]
        tfac = 1 - .703e-5 * (alt)
        eas2tas = 1 / torch.pow(tfac, 4.14)
        eas2tas = torch.sqrt(eas2tas)
        return eas2tas
    
    def get_accels(self):
        # 根据飞行状态计算三轴过载
        grav = 32.174
        xdot = self.get_extended_state()
        sina = torch.sin(self.s[:, 7])
        cosa = torch.cos(self.s[:, 7])
        sinb = torch.sin(self.s[:, 8])
        cosb = torch.cos(self.s[:, 8])
        vel_u = self.s[:, 6] * cosb * cosa
        vel_v = self.s[:, 6] * sinb
        vel_w = self.s[:, 6] * cosb * sina
        u_dot = cosb * cosa * xdot[:, 6] - self.s[:, 6] * sinb * cosa * xdot[:, 8] - self.s[:, 6] * cosb * sina * xdot[:, 7]
        v_dot = sinb * xdot[:, 6] + self.s[:, 6] * cosb * xdot[:, 8]
        w_dot = cosb * sina * xdot[:, 6] - self.s[:, 6] * sinb * sina * xdot[:, 8] + self.s[:, 6] * cosb * cosa * xdot[:, 7]
        nx_cg = 1.0 / grav * (u_dot + self.s[:, 10] * vel_w - self.s[:, 11] * vel_v) + torch.sin(self.s[:, 4])
        ny_cg = 1.0 / grav * (v_dot + self.s[:, 11] * vel_u - self.s[:, 9] * vel_w) - torch.cos(self.s[:, 4]) * torch.sin(self.s[:, 3])
        nz_cg = -1.0 / grav * (w_dot + self.s[:, 9] * vel_v - self.s[:, 10] * vel_u) + torch.cos(self.s[:, 4]) * torch.cos(self.s[:, 3])
        return nx_cg, ny_cg, nz_cg

    def get_atmos(self):
        # 根据高度和速度计算动压、马赫数、静压
        alt = self.s[:, 2]
        vt = self.s[:, 6]
        rho0 = 2.377e-3
        tfac = 1 - .703e-5 * (alt)
        temp = 519.0 * tfac
        temp = (alt >= 35000.0) * 390 + (alt < 35000.0) * temp
        rho = rho0 * pow(tfac, 4.14)
        mach = (vt) / torch.sqrt(1.4 * 1716.3 * temp)
        qbar = .5 * rho * pow(vt, 2)
        ps = 1715.0 * rho * temp

        ps = (ps == 0) * 1715 + (ps != 0) * ps

        return (mach, qbar, ps)
