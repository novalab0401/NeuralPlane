import torch

# F100-PW-229 as LAG's JSBSim F-16 has it (LAG/envs/JSBSim/data/engine/F100-PW-229.xml), run the way JSBSim's
# FGTurbine runs it. Rows: Mach. Columns: density altitude (ft). Values are fractions of the sea-level static thrust.
MACH = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4]
ALT = [-10000.0, 0.0, 10000.0, 20000.0, 30000.0, 40000.0, 50000.0, 60000.0]
MIL_LBS, MAX_LBS = 17800.0, 29000.0
WEIGHT_LBS, FUEL_LBS = 20630.0, 3000.0     # LAG's F-16 at start: empty 17,400 + pilot 230 + two internal tanks of 1,500
IDLE = [[0.0430, 0.0488, 0.0528, 0.0694, 0.0899, 0.1183, 0.1467, 0.0],
        [0.0500, 0.0501, 0.0335, 0.0544, 0.0797, 0.1049, 0.1342, 0.0],
        [0.0040, 0.0047, 0.0020, 0.0272, 0.0595, 0.0891, 0.1203, 0.0],
        [-0.0804, -0.0804, -0.0560, -0.0237, 0.0276, 0.0718, 0.1073, 0.0],
        [-0.2129, -0.2129, -0.1498, -0.1025, 0.0474, 0.0868, 0.0900, 0.0],
        [-0.2839, -0.2839, -0.1104, -0.0469, -0.0270, 0.0552, 0.0800, 0.0],
        [-0.2839, -0.2839, -0.1104, -0.0469, -0.0270, 0.0552, 0.0800, 0.0],    # the file stops at Mach 1.0;
        [-0.2839, -0.2839, -0.1104, -0.0469, -0.0270, 0.0552, 0.0800, 0.0]]    # JSBSim holds the last row
MIL = [[1.2600, 1.0000, 0.7400, 0.5340, 0.3720, 0.2410, 0.1490, 0.0],
       [1.1710, 0.9340, 0.6970, 0.5060, 0.3550, 0.2310, 0.1430, 0.0],
       [1.1500, 0.9210, 0.6920, 0.5060, 0.3570, 0.2330, 0.1450, 0.0],
       [1.1810, 0.9510, 0.7210, 0.5320, 0.3780, 0.2480, 0.1540, 0.0],
       [1.2580, 1.0200, 0.7820, 0.5820, 0.4170, 0.2750, 0.1700, 0.0],
       [1.3690, 1.1200, 0.8710, 0.6510, 0.4750, 0.3150, 0.1950, 0.0],
       [1.4850, 1.2300, 0.9750, 0.7440, 0.5450, 0.3640, 0.2250, 0.0],
       [1.5941, 1.3400, 1.0860, 0.8450, 0.6280, 0.4240, 0.2630, 0.0]]
AUG = [[1.1816, 1.0000, 0.8184, 0.6627, 0.5280, 0.3756, 0.2327, 0.0],
       [1.1308, 0.9599, 0.7890, 0.6406, 0.5116, 0.3645, 0.2258, 0.0],
       [1.1150, 0.9474, 0.7798, 0.6340, 0.5070, 0.3615, 0.2240, 0.0],
       [1.1284, 0.9589, 0.7894, 0.6420, 0.5134, 0.3661, 0.2268, 0.0],
       [1.1707, 0.9942, 0.8177, 0.6647, 0.5309, 0.3784, 0.2345, 0.0],
       [1.2411, 1.0529, 0.8648, 0.7017, 0.5596, 0.3983, 0.2467, 0.0],
       [1.3287, 1.1254, 0.9221, 0.7462, 0.5936, 0.4219, 0.2614, 0.0],
       [1.4365, 1.2149, 0.9933, 0.8021, 0.6360, 0.4509, 0.2794, 0.0]]


class F100Engine:
    """
    Thrust of n F100 engines from throttle, Mach and altitude, matching LAG's JSBSim F-16:
    - the F-16 throttle channel doubles the command: position = 2 x command. Position 0..1 is dry thrust, idle to
      military power, growing with the square of the core speed (N2); position 1..2 adds afterburner linearly up to
      maximum thrust;
    - LAG limits the command to 0.9 (position 1.8, 80% afterburner);
    - spool: the core speed (0 = idle, 1 = military) rises at 0.15 + 0.35 x itself per second, so slowly at first and
      faster as it winds up (idle to military in about 4 s), and falls at 1.1 per second; fitted to JSBSim's spool
      curves. The afterburner part acts at once, as in JSBSim.
    - fuel: the aircraft gets lighter as JSBSim's does (weight loss measured there: about 0.15 lb/s + 0.135 lb/s per
      1000 lb of dry thrust, and 0.48 lb/s per 1000 lb of total thrust in afterburner). mass_ratio is weight now /
      weight at start; with the fuel gone, thrust falls to idle.
    Checked against JSBSim with the aircraft held still (renders/lag_transfer/engine_check.txt).
    """

    def __init__(self, n, device, throttle_max=0.9, spool_up=(0.15, 0.35), spool_down=1.1):
        self.device = torch.device(device)
        t = lambda x: torch.tensor(x, dtype=torch.float32, device=self.device)
        self.mach, self.alt = t(MACH), t(ALT)
        self.idle, self.mil, self.aug = t(IDLE), t(MIL), t(AUG)
        self.throttle_max, self.spool_up, self.spool_down = throttle_max, spool_up, spool_down
        self.n2 = torch.zeros(n, device=self.device)        # dry core speed, 0 = idle, 1 = military power
        self.burned = torch.zeros(n, device=self.device)    # fuel used, lb

    def reset(self, mask, n2=0.0):
        self.n2[mask] = n2
        self.burned[mask] = 0.0

    @property
    def mass_ratio(self):
        return (WEIGHT_LBS - self.burned) / WEIGHT_LBS

    def _lookup(self, table, mach, alt):
        """Bilinear interpolation, held at the edges like a JSBSim table."""
        def axis(grid, x):
            x = x.clamp(grid[0], grid[-1])
            i = (torch.searchsorted(grid, x.contiguous(), right=True) - 1).clamp(0, len(grid) - 2)
            return i, (x - grid[i]) / (grid[i + 1] - grid[i])
        i, a = axis(self.mach, mach)
        j, b = axis(self.alt, alt)
        return ((1 - a) * (1 - b) * table[i, j] + a * (1 - b) * table[i + 1, j]
                + (1 - a) * b * table[i, j + 1] + a * b * table[i + 1, j + 1])

    def limits(self, mach, alt):
        """Idle, military and maximum-afterburner thrust (lb) at this Mach and altitude."""
        idle = MIL_LBS * self._lookup(self.idle, mach, alt)
        mil = idle + (MIL_LBS - idle) * self._lookup(self.mil, mach, alt)
        return idle, mil, MAX_LBS * self._lookup(self.aug, mach, alt)

    def step(self, throttle, mach, alt, dt):
        """throttle: command fraction 0..1 of the allowed range (0.9 of the lever in LAG). Returns thrust in lb."""
        position = 2.0 * self.throttle_max * throttle.clamp(0, 1)
        dry, augment = position.clamp(max=1.0), (position - 1.0).clamp(min=0.0)
        up = (self.spool_up[0] + self.spool_up[1] * self.n2) * dt
        step = torch.where(dry > self.n2, up, torch.full_like(dry, self.spool_down * dt))
        self.n2 = self.n2 + (dry - self.n2).clamp(-1, 1).sign() * torch.minimum((dry - self.n2).abs(), step)
        idle, mil, maximum = self.limits(mach, alt)
        dry_thrust = idle + (mil - idle) * self.n2 ** 2
        thrust = dry_thrust + augment * (maximum - dry_thrust)
        empty = self.burned >= FUEL_LBS
        thrust = torch.where(empty, idle.clamp(max=0.0), thrust)
        loss = torch.where(augment > 0, 0.484e-3 * thrust, 0.15 + 0.135e-3 * dry_thrust.clamp(min=0.0))
        self.burned = (self.burned + loss * dt * ~empty).clamp(max=FUEL_LBS)
        return thrust
