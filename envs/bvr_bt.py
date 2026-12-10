"""
A behaviour-tree opponent for BVREnv (2026-12-10, renders/lag_transfer/overnight_1210/WORKLOG.md section 10).

The tree is evaluated for every aircraft at once on the GPU. A node gets the mask of aircraft still undecided; a leaf
whose condition holds writes its action into those rows and marks them decided, so a Fallback (selector) passes only
the rest to its next child. One tick = one decision of BVREnv (heading offset from the enemy, climb angle, speed,
launch), the same discrete action the policy chooses, read from the same observation the policy sees (BVREnv._obs).

    Fallback
    |- Defend                    a missile is flying at me (warning)
    |   |- LastDitch               it is close: turn away hard and dive
    |   |- Notch                   (beamer) put it on the beam, dive
    |   '- Drag                    (dragger) turn tail, full speed, dive
    |- Skate                     (skater) the enemy's radar is on me inside my minimum abort range (MAR): turn cold
    |                            without waiting for a warning, recommit once the range has opened again
    |- Shoot                     can launch, inside my launch range, my shot discipline allows it
    |- Support                   my missile flies, its seeker not yet on: crank, keep the target in my radar
    |- Winchester                out of missiles, none flying: (runner) go home, else keep pressing
    '- Intercept                 fly at the enemy, climb to my preferred altitude, full speed

Every fight draws its own pilot (BVRBehaviorTree.reset): launch range, when to start defending, beam or drag, crank
angle, whether to fire a second shot while the first is in the air, preferred altitude, whether to run when empty.
So one opponent setting covers a family of BVR pilots instead of one rule.

Skate (2026-12-10, WORKLOG section 15) is off unless bt_p_skate > 0. With missile_warning: active a pilot hears of a
missile only once its seeker is on, a few km out, which is too late to defend; real pilots therefore keep to a
timeline instead: shoot, support, and turn cold at their MAR whether or not they know of a missile, then come back hot.
With bt_p_skate = 0 nothing is drawn for it, so the random stream and every other pilot stay exactly as before.

BVREnv uses it when the config says scripted_pilot: bt (BVREnv.scripted_action); config bt_* keys set the ranges.
`node` holds the leaf that decided for each aircraft (NODES), for statistics and videos.
"""
import torch

NODES = ('last_ditch', 'notch', 'drag', 'shoot', 'support', 'winchester_run', 'winchester_press', 'intercept', 'skate')


class BVRBehaviorTree:
    def __init__(self, env):
        self.env = env
        cfg = env.config
        if env.continuous:
            raise NotImplementedError('the behaviour-tree opponent picks discrete options')
        n, dev = env.n, env.device
        self.H = cfg.heading_offsets_deg.index
        self.C = cfg.climb_angles_deg.index
        self.n_speed = len(cfg.speeds_fps)
        # ranges each fight's pilot is drawn from (config bt_* overrides)
        self.r_launch = getattr(cfg, 'bt_launch_range_km', cfg.scripted_launch_range_km)
        self.r_defend = getattr(cfg, 'bt_defend_range_km', [15.0, 50.0])     # missile range that starts the defence (overnight_1210 section 10)
        self.r_last = getattr(cfg, 'bt_last_ditch_km', [3.0, 6.0])
        self.p_beam = getattr(cfg, 'bt_p_notch', 0.5)                        # beamers vs draggers
        self.p_crank60 = getattr(cfg, 'bt_p_crank60', 0.5)                   # crank 60 deg vs 30 deg
        self.p_double = getattr(cfg, 'bt_p_second_shot', 0.3)                # fires again while its missile flies
        self.r_alt = getattr(cfg, 'bt_preferred_altitude_ft', [20000.0, 34000.0])
        self.p_run = getattr(cfg, 'bt_p_run_when_empty', 0.5)
        self.p_skate = getattr(cfg, 'bt_p_skate', 0.0)                       # turns cold at its MAR (section 15)
        self.r_mar = getattr(cfg, 'bt_mar_km', [15.0, 30.0])                 # minimum abort range, capped at 0.8 x launch range
        self.recommit_m = getattr(cfg, 'bt_recommit_km', 10.0) * 1000.0     # comes back hot at MAR + this
        z = lambda dtype=torch.float32: torch.zeros(n, dtype=dtype, device=dev)
        self.launch_m, self.defend_m, self.last_m, self.alt_ft = z(), z(), z(), z()
        self.beamer, self.crank60, self.double, self.runner = (z(torch.bool) for _ in range(4))
        self.skater, self.cold, self.mar_m = z(torch.bool), z(torch.bool), z()
        self.node = torch.full((n,), -1, dtype=torch.long, device=dev)

    def reset(self, env_mask):
        """Draw a new pilot for both aircraft of each restarted fight."""
        e = self.env
        rows = env_mask.repeat_interleave(2)
        k = int(rows.sum())
        if k == 0:
            return
        u = lambda b: e._uniform(b, k)
        self.launch_m[rows] = u(self.r_launch) * 1000.0
        self.defend_m[rows] = u(self.r_defend) * 1000.0
        self.last_m[rows] = u(self.r_last) * 1000.0
        self.alt_ft[rows] = u(self.r_alt)
        self.beamer[rows] = u((0.0, 1.0)) < self.p_beam
        self.crank60[rows] = u((0.0, 1.0)) < self.p_crank60
        self.double[rows] = u((0.0, 1.0)) < self.p_double
        self.runner[rows] = u((0.0, 1.0)) < self.p_run
        self.cold[rows] = False
        if self.p_skate > 0:                     # drawn only when used, so the stream is unchanged otherwise
            self.skater[rows] = u((0.0, 1.0)) < self.p_skate
            self.mar_m[rows] = torch.minimum(u(self.r_mar) * 1000.0, 0.8 * self.launch_m[rows])
        self.node[rows] = -1

    def act(self, obs):
        """One tick for every aircraft: (n, 4) discrete actions."""
        H, C = self.H, self.C
        n, dev = obs.shape[0], obs.device
        act = torch.zeros((n, 4), dtype=torch.long, device=dev)
        node = torch.full((n,), -1, dtype=torch.long, device=dev)
        todo = torch.ones(n, dtype=torch.bool, device=dev)

        alt_ft = obs[:, 0] * 5000 / 0.3048
        side = torch.where(obs[:, 11] >= 0, -1, 1)              # turn so the enemy stays on the side it is on
        hd = lambda deg: torch.where(side < 0, H(-deg), H(deg)) if deg not in (0, 180) else torch.full_like(side, H(deg))
        warned, m_rng = obs[:, 21] > 0.5, obs[:, 24] * 20000
        can_fire, rng = obs[:, 9] > 0.5, obs[:, 15] * 50000
        missiles_left, enemy_alive = obs[:, 8] > 1e-6, obs[:, 10] > 0.5
        mine, mine_locked = obs[:, 28] > 0.5, obs[:, 30] > 0.5
        dive = torch.where(alt_ft > 16000, C(-20), C(-10))
        level_to = lambda target: torch.where(alt_ft < target - 2000, C(10), torch.where(alt_ft > target + 2000, C(-10), C(0)))
        fast, mid = self.n_speed - 1, max(self.n_speed - 2, 0)

        def leaf(cond, k, heading, climb, speed, fire=None):
            nonlocal todo
            m = todo & cond
            act[:, 0] = torch.where(m, heading, act[:, 0])
            act[:, 1] = torch.where(m, climb, act[:, 1])
            act[:, 2] = torch.where(m, torch.as_tensor(speed, device=dev).expand(n), act[:, 2])
            if fire is not None:
                act[:, 3] = torch.where(m, fire.long(), act[:, 3])
            node[m] = k
            todo = todo & ~m

        # Defend
        defend = warned & (m_rng <= self.defend_m)
        leaf(defend & (m_rng <= self.last_m), 0, hd(135), dive, fast)
        leaf(defend & self.beamer, 1, hd(90), dive, fast)
        leaf(defend, 2, hd(180), dive, fast)
        # Skate: cold from MAR (while the enemy's radar is on me) until MAR + recommit
        if self.p_skate > 0:
            spiked = obs[:, 20] > 0.5
            self.cold = self.skater & enemy_alive & (self.cold | (spiked & (rng <= self.mar_m))) & (rng <= self.mar_m + self.recommit_m)
            leaf(self.cold, 8, hd(180), torch.where(alt_ft > 16000, C(-10), C(0)), fast)
        # Shoot: inside my range, and either nothing of mine is flying or I am a second-shot pilot and it is close
        disciplined = ~mine | (self.double & (rng <= 0.7 * self.launch_m))
        leaf(can_fire & (rng <= self.launch_m) & disciplined, 3, hd(0), level_to(self.alt_ft), fast, fire=torch.ones_like(todo))
        # Support my missile until its own seeker has the target
        crank = torch.where(self.crank60, hd(60), hd(30))
        leaf(mine & ~mine_locked & enemy_alive, 4, crank, C(0), mid)
        # Winchester
        empty = ~missiles_left & ~mine
        leaf(empty & self.runner, 5, hd(180), C(0), fast)
        leaf(empty, 6, hd(0), level_to(self.alt_ft), fast)
        # Intercept
        leaf(todo, 7, hd(0), level_to(self.alt_ft), fast)
        self.node = node
        return act
