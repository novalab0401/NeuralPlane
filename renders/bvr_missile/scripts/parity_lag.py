"""
Check that MissileModel(AIM9L_LAG) reproduces LAG's MissileSimulator step by step.

Both missiles are launched from the same aircraft state and chase the same scripted target; the script
prints the largest position difference along the flight and whether both end the same way on the same step.

LAG's module imports jsbsim, pymap3d and gymnasium, which aren't installed in this env. The missile code
only uses pymap3d (to turn its position into an altitude for air density), so the three are replaced by
stand-ins here, with a flat-earth altitude (altitude = up). Run from anywhere:
    python renders/bvr_missile/scripts/parity_lag.py
"""
import importlib.util
import os
import sys
import types
import numpy as np
import torch

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
LAG = os.path.abspath(os.path.join(ROOT, '..', 'LAG'))

# stand-ins for the packages LAG imports
sys.modules['jsbsim'] = types.ModuleType('jsbsim')
pymap3d = types.ModuleType('pymap3d')
pymap3d.ned2geodetic = lambda n, e, d, lat0, lon0, alt0: (lat0, lon0, alt0 - d)
pymap3d.geodetic2ned = lambda lat, lon, alt, lat0, lon0, alt0: (0.0, 0.0, alt0 - alt)
sys.modules['pymap3d'] = pymap3d
gymnasium, spaces = types.ModuleType('gymnasium'), types.ModuleType('gymnasium.spaces')
spaces.Box = spaces.Discrete = type('Space', (), {'__init__': lambda self, *a, **k: None})
gymnasium.spaces = spaces
sys.modules['gymnasium'], sys.modules['gymnasium.spaces'] = gymnasium, spaces

sys.path.insert(0, LAG)
from envs.JSBSim.core.simulatior import MissileSimulator  # noqa: E402

spec = importlib.util.spec_from_file_location('missile_model', os.path.join(ROOT, 'envs', 'models', 'missile_model.py'))
missile_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(missile_model)
MissileModel, AIM9L_LAG = missile_model.MissileModel, missile_model.AIM9L_LAG


class Plane:
    """The few things LAG's missile asks of an aircraft."""

    def __init__(self, dt, pos, vel, pitch=0.0, heading=0.0):
        self.dt, self.color = dt, 'Red'
        self.lon0, self.lat0, self.alt0 = 120.0, 60.0, 0.0
        self.pos, self.vel = np.array(pos, dtype=float), np.array(vel, dtype=float)
        self.rpy = np.array([0.0, pitch, heading])
        self.launch_missiles, self.under_missiles = [], []
        self.is_alive = True

    def get_geodetic(self):
        return np.array([self.lon0, self.lat0, self.pos[2]])

    def get_position(self):
        return self.pos

    def get_velocity(self):
        return self.vel

    def get_rpy(self):
        return self.rpy

    def shotdown(self):
        self.is_alive = False


def target_state(case, t):
    """Scripted target: position and velocity (north, east, up) in m at time t."""
    speed, alt = 250.0, 6000.0
    if case == 'head-on, level':
        return np.array([9000.0 - speed * t, 500.0, alt]), np.array([-speed, 0.0, 0.0])
    if case == 'crossing, 6 g turn':
        omega = 6 * 9.81 / speed
        ang = omega * t
        return (np.array([6000.0 + speed / omega * np.sin(ang), 2000.0 - speed / omega * (1 - np.cos(ang)), alt + 30.0 * t]),
                np.array([speed * np.cos(ang), -speed * np.sin(ang), 30.0]))
    if case == 'tail chase, out of reach':
        return np.array([14000.0 + speed * t, -1000.0, alt + 2000.0]), np.array([speed, 0.0, 0.0])
    raise ValueError(case)


def run(case, dt, dtype, device):
    shooter = Plane(dt, pos=[0.0, 0.0, 6000.0], vel=[240.0, 5.0, 10.0], pitch=0.05, heading=0.02)
    tgt_pos, tgt_vel = target_state(case, 0.0)
    target = Plane(dt, tgt_pos, tgt_vel)
    lag = MissileSimulator.create(parent=shooter, target=target, uid='A0101')

    as_t = lambda x: torch.tensor(np.array(x), dtype=dtype, device=device).reshape(1, -1)
    ours = MissileModel(1, device, dt, AIM9L_LAG, dtype=dtype)
    ours.launch(torch.ones(1, dtype=torch.bool, device=device), as_t(shooter.pos), as_t(shooter.vel),
                as_t(shooter.rpy[1]).reshape(1), as_t(shooter.rpy[2]).reshape(1))

    max_diff, end = 0.0, {}
    for k in range(int(70 / dt)):
        target.pos, target.vel = target_state(case, k * dt)
        if lag.is_alive:
            lag.run()
        if bool(ours.is_alive[0]):
            ours.step(as_t(target.pos), as_t(target.vel))  # LAG's missile may have just shot the shared target down
        diff = np.linalg.norm(lag.get_position() - ours.pos[0].double().cpu().numpy())
        max_diff = max(max_diff, diff)
        if lag.is_done and 'lag' not in end:
            end['lag'] = (k, 'HIT' if lag.is_success else 'MISS')
        if not bool(ours.is_alive[0]) and 'ours' not in end:
            end['ours'] = (k, 'HIT' if int(ours.status[0]) == MissileModel.HIT else 'MISS')
        if len(end) == 2:
            break
    return max_diff, end


if __name__ == '__main__':
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f"{'target':28s} {'dt':>6s} {'precision':>14s} {'LAG end':>16s} {'ours end':>16s} {'max pos diff (m)':>18s}")
    for case in ('head-on, level', 'crossing, 6 g turn', 'tail chase, out of reach'):
        for dt in (0.2, 0.02):
            for name, dtype, dev in (('float64 cpu', torch.float64, 'cpu'), ('float32 gpu', torch.float32, device)):
                diff, end = run(case, dt, dtype, dev)
                fmt = lambda e: f"{e[1]} @ {e[0] * dt:5.1f} s"
                print(f"{case:28s} {dt:6.2f} {name:>14s} {fmt(end['lag']):>16s} {fmt(end['ours']):>16s} {diff:18.3e}")
