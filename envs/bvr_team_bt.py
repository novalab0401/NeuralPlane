"""
The 2-ship behaviour-tree opponent for BVRTeamEnv (red flight), 2026-12-17, branch dev_2v2.

Research plan 3.5 (Notion 4380031a6593809fa4d0d6fc18b22af0): "2기 BT. 기존 envs/bvr_bt.py의 무작위 조종사 특성에 표적 배정을
더한다. BT도 같은 레이더·링크 규칙을 따른다." It is envs/bvr_bt.py's tree, ported to the 2v2 observation, plus a sort.

Inputs: each red aircraft decides from its own row of BVRTeamEnv._obs() (the same 65 numbers a blue policy gets, seen
from red's side: red's radar tracks, red's datalink, red's estimate of each blue aircraft), plus one number its lead
passes it over the radio (the sort). Nothing else of the simulator is read. Red's information condition is set by the
config's red_* keys (red_enemy_info, red_ally_info, red_link_loss), so it stays the same whatever Exp 0-3 does to blue.

    Sort (lead only; the wingman takes the other contact)       target assignment, before the tree
    Fallback
    |- Defend                    a missile I know of flies at me (warning)
    |   |- LastDitch               it is close: turn away hard and dive           (headings from the MISSILE's direction)
    |   |- Notch                   (beamer) put it on the beam, dive
    |   '- Drag                    (dragger) turn tail, full speed, dive
    |- Skate                     (skater, off by default) cold at my MAR while "inside its radar" (needs rwr: true)
    |- Shoot                     can launch at MY target, inside my launch range (estimated), shot discipline allows it
    |- Support                   my missile flies, its seeker not yet on: crank off MY target (1v1 leaf, unchanged)
    |- Winchester                out of missiles, none flying: (runner) go home, else keep pressing
    '- Intercept                 fly at MY target, climb to my preferred altitude, full speed

Sort (standard two-ship contract; sources in renders/bvr_team/BT_2SHIP_REVIEW.md): the lead looks at the two contacts
it knows of and splits them on the more distinct of the two features: lateral (azimuth sort: lead takes the left one,
wing the right) or along the line of sight (range sort: lead takes the leading, nearer one, wing the trailer). The
sort is redone every decision while the group is farther than bt_sort_km (40 nm, the sort range in the F-14 timeline
source) and then held. A dead target frees its owner: both go for the survivor. If the lead is down the wingman takes
the nearest live contact. The wingman hears the sort perfectly (voice radio; not degraded by red_link_loss).

Every red aircraft draws its own pilot per fight, as in envs/bvr_bt.py, from its own random generator, so the fights'
starting conditions are the same with this opponent as with the rule (opponent: scripted, scripted_pilot: rule).
"""
import math
import weakref
import torch

NODES = ('last_ditch', 'notch', 'drag', 'shoot', 'support', 'winchester_run', 'winchester_press', 'intercept', 'skate')


class TeamObsIndex:
    """Where things are in a row of BVRTeamEnv._obs() (team_size k)."""
    def __init__(self, k):
        self.k = k
        self.alt, self.missiles_left, self.alive = 0, 8, 10
        self.wing = 11                                # first wingman block (10 numbers), k-1 of them
        self.enemy = 11 + 10 * (k - 1)                # k enemy blocks of 16
        self.threat = self.enemy + 16 * k             # 7
        self.mine = self.threat + 7                   # 5
        self.size = self.mine + 5
    # offsets inside an enemy block
    KNOWN, TRACKED, LOCK, AGE, ALIVE, DIR_SIN, DIR_COS, RANGE, CLOSING, DALT, ASP_SIN, ASP_COS, SPEED, CAN, INSIDE, ON_IT = range(16)
    # offsets inside the wingman block
    W_SHOWN, W_LINK, W_DIR_SIN, W_DIR_COS, W_RANGE = range(5)


class TeamBehaviorTree:
    def __init__(self, env, seed=None, team=1):
        """team: the flight it flies (1 red, the opponent; 0 blue only for BT-vs-BT baselines)."""
        # The environment owns this tree. Avoid deferring its CUDA cleanup to cyclic GC.
        self.env = weakref.proxy(env)
        cfg = env.config
        n, dev, k = env.n, env.device, env.k
        assert k == 2, 'the 2-ship tree sorts two contacts between two aircraft'
        self.ix = TeamObsIndex(k)
        self.H = cfg.heading_offsets_deg.index
        self.C = cfg.climb_angles_deg.index
        self.offsets = torch.deg2rad(torch.tensor(cfg.heading_offsets_deg, dtype=torch.float32, device=dev))
        self.n_speed = len(cfg.speeds_fps)
        self.gen = torch.Generator()
        if seed is None:
            self.gen.seed()
        else:
            self.gen.manual_seed(seed)
        self.seed = self.gen.initial_seed()                  # the seed really used (drawn when none was given)
        # pilot ranges (the 1v1 tree's config keys and defaults)
        self.r_launch = getattr(cfg, 'bt_launch_range_km', cfg.scripted_launch_range_km)
        self.r_defend = getattr(cfg, 'bt_defend_range_km', [15.0, 50.0])
        self.r_last = getattr(cfg, 'bt_last_ditch_km', [3.0, 6.0])
        self.p_beam = getattr(cfg, 'bt_p_notch', 0.5)
        self.p_crank60 = getattr(cfg, 'bt_p_crank60', 0.5)
        self.p_double = getattr(cfg, 'bt_p_second_shot', 0.3)
        self.r_alt = getattr(cfg, 'bt_preferred_altitude_ft', [20000.0, 34000.0])
        self.p_run = getattr(cfg, 'bt_p_run_when_empty', 0.5)
        self.p_skate = getattr(cfg, 'bt_p_skate', 0.0)
        self.r_mar = getattr(cfg, 'bt_mar_km', [15.0, 30.0])
        self.recommit_m = getattr(cfg, 'bt_recommit_km', 10.0) * 1000.0
        self.sort_m = getattr(cfg, 'bt_sort_km', 74.0) * 1000.0             # 40 nm
        z = lambda dtype=torch.float32: torch.zeros(n, dtype=dtype, device=dev)
        self.launch_m, self.defend_m, self.last_m, self.alt_ft = z(), z(), z(), z()
        self.beamer, self.crank60, self.double, self.runner = (z(torch.bool) for _ in range(4))
        self.skater, self.cold, self.mar_m = z(torch.bool), z(torch.bool), z()
        self.target = z(torch.long)                  # my sorted contact (0..k-1)
        self.sorted = z(torch.bool)                  # the lead's sort is held (group came inside bt_sort_km)
        self.sort_kind = z(torch.long)               # 0 azimuth, 1 range (lead rows; for statistics)
        # node: the CURRENT state, the leaf of the aircraft's last decision in the fight now running (-1 after a
        # reset or once it is down). last_node: the RECORD of the last decision made, kept through the reset that
        # follows a fight's end, for statistics (-1 = the aircraft made no decision: not mine, or already down)
        self.node = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.last_node = torch.full((n,), -1, dtype=torch.long, device=dev)
        rows = torch.arange(n, device=dev)
        self.red = env.team == team                                           # the rows this tree flies
        self.is_lead = self.red & (rows % k == 0)
        self.lead_of = env.fight * env.A + team * k                           # row of the lead of that flight

    def _u(self, bounds, size):
        return bounds[0] + (bounds[1] - bounds[0]) * torch.rand(size, generator=self.gen).to(self.env.device)

    def reset(self, env_mask):
        """Draw a new pilot for each aircraft of my flight in each restarted fight."""
        rows = env_mask.repeat_interleave(self.env.A) & self.red
        m = int(rows.sum())
        if m == 0:
            return
        u = lambda b: self._u(b, m)
        self.launch_m[rows] = u(self.r_launch) * 1000.0
        self.defend_m[rows] = u(self.r_defend) * 1000.0
        self.last_m[rows] = u(self.r_last) * 1000.0
        self.alt_ft[rows] = u(self.r_alt)
        self.beamer[rows] = u((0.0, 1.0)) < self.p_beam
        self.crank60[rows] = u((0.0, 1.0)) < self.p_crank60
        self.double[rows] = u((0.0, 1.0)) < self.p_double
        self.runner[rows] = u((0.0, 1.0)) < self.p_run
        self.cold[rows] = False
        if self.p_skate > 0:
            self.skater[rows] = u((0.0, 1.0)) < self.p_skate
            self.mar_m[rows] = torch.minimum(u(self.r_mar) * 1000.0, 0.8 * self.launch_m[rows])
        self.sorted[rows] = False
        self.node[rows] = -1

    # ------------------------------------------------------------------ target assignment
    def _sort(self, obs):
        """The lead splits the two contacts from its own picture; the wingman takes the other one."""
        ix, k = self.ix, self.ix.k
        e = lambda j, off: obs[:, ix.enemy + 16 * j + off]
        alive = torch.stack([e(j, ix.ALIVE) > 0.5 for j in range(k)], -1)                 # (n, 2)
        rng = torch.stack([e(j, ix.RANGE) for j in range(k)], -1) * 50000
        # contacts in my heading frame: x ahead, y to the right
        x = rng * torch.stack([e(j, ix.DIR_COS) for j in range(k)], -1)
        y = rng * torch.stack([e(j, ix.DIR_SIN) for j in range(k)], -1)
        cx, cy = x.mean(1, keepdim=True), y.mean(1, keepdim=True)
        los = torch.cat((cx, cy), 1) / torch.cat((cx, cy), 1).norm(dim=1, keepdim=True).clamp(min=1.0)
        along = x * los[:, :1] + y * los[:, 1:]                       # down the line of sight
        lateral = -x * los[:, 1:] + y * los[:, :1]                    # + = right of the line of sight
        az_sep, rng_sep = (lateral[:, 0] - lateral[:, 1]).abs(), (along[:, 0] - along[:, 1]).abs()
        by_range = rng_sep > az_sep
        lead_pick = torch.where(by_range, (along[:, 1] < along[:, 0]).long(), (lateral[:, 1] < lateral[:, 0]).long())
        group_m = torch.cat((cx, cy), 1).norm(dim=1)

        lead = self.is_lead
        redo = lead & ~self.sorted
        self.target = torch.where(redo, lead_pick, self.target)
        self.sort_kind = torch.where(redo, by_range.long(), self.sort_kind)
        self.sorted = self.sorted | (lead & (group_m <= self.sort_m))
        # wingman: the other contact, if its lead is alive (shown in its wingman block), else the nearest live one
        lead_target = self.target[self.lead_of]
        lead_up = obs[:, ix.wing + ix.W_SHOWN] > 0.5
        near = torch.where(alive, rng, torch.full_like(rng, float('inf'))).argmin(1)
        wing = self.red & ~lead
        self.target = torch.where(wing, torch.where(lead_up, 1 - lead_target, near), self.target)
        # a dead contact frees its owner: the other one (if alive)
        mine_dead = ~alive.gather(1, self.target[:, None]).squeeze(1)
        self.target = torch.where(self.red & mine_dead & alive.any(1), alive.float().argmax(1), self.target)
        return self.target

    # ------------------------------------------------------------------ one tick
    def act(self, obs):
        """(n, 5) discrete actions for my flight's live aircraft; rows of other or downed aircraft stay 0."""
        ix, H, C = self.ix, self.H, self.C
        n, dev = obs.shape[0], obs.device
        tgt = self._sort(obs)
        act = torch.zeros((n, 5), dtype=torch.long, device=dev)
        act[:, 4] = tgt
        node = torch.full((n,), -1, dtype=torch.long, device=dev)
        todo = self.red & (obs[:, ix.alive] > 0.5)        # my flight's aircraft still flying (own alive flag)

        te = lambda off: obs.gather(1, (ix.enemy + 16 * tgt + off)[:, None]).squeeze(1)     # my target's entry
        alt_ft = obs[:, ix.alt] * 5000 / 0.3048
        side = torch.where(te(ix.DIR_SIN) >= 0, -1, 1)
        hd = lambda deg: torch.where(side < 0, H(-deg), H(deg)) if deg not in (0, 180) else torch.full_like(side, H(deg))
        T = ix.threat
        warned, m_rng = obs[:, T] > 0.5, obs[:, T + 3] * 20000
        can_fire, rng = te(ix.CAN) > 0.5, te(ix.RANGE) * 50000
        missiles_left, enemy_alive = obs[:, ix.missiles_left] > 1e-6, te(ix.ALIVE) > 0.5
        mine, mine_locked = obs[:, ix.mine] > 0.5, obs[:, ix.mine + 2] > 0.5
        dive = torch.where(alt_ft > 16000, C(-20), C(-10))
        level_to = lambda target: torch.where(alt_ft < target - 2000, C(10), torch.where(alt_ft > target + 2000, C(-10), C(0)))
        fast, mid = self.n_speed - 1, max(self.n_speed - 2, 0)

        # defensive headings are set from the missile's direction (in 2v2 it need not come from my target); the
        # action is an offset from my target's direction, so the wanted heading is rounded to the nearest offset
        m_dir = torch.atan2(obs[:, T + 1], obs[:, T + 2])                   # missile, from my heading
        t_dir = torch.atan2(te(ix.DIR_SIN), te(ix.DIR_COS))                 # my target, from my heading
        m_side = torch.where(obs[:, T + 1] >= 0, -1.0, 1.0)                 # keep the missile on the side it is on

        def away(deg):
            want = m_dir + m_side * math.radians(deg) if deg != 180 else m_dir + math.pi
            diff = torch.atan2(torch.sin(want - t_dir), torch.cos(want - t_dir))
            gap = torch.atan2(torch.sin(diff[:, None] - self.offsets), torch.cos(diff[:, None] - self.offsets)).abs()
            return gap.argmin(1)

        def leaf(cond, kk, heading, climb, speed, fire=None):
            nonlocal todo
            m = todo & cond
            act[:, 0] = torch.where(m, heading, act[:, 0])
            act[:, 1] = torch.where(m, climb, act[:, 1])
            act[:, 2] = torch.where(m, torch.as_tensor(speed, device=dev).expand(n), act[:, 2])
            if fire is not None:
                act[:, 3] = torch.where(m, fire.long(), act[:, 3])
            node[m] = kk
            todo = todo & ~m

        defend = warned & (m_rng <= self.defend_m)
        leaf(defend & (m_rng <= self.last_m), 0, away(135), dive, fast)
        leaf(defend & self.beamer, 1, away(90), dive, fast)
        leaf(defend, 2, away(180), dive, fast)
        if self.p_skate > 0:
            spiked = te(ix.INSIDE) > 0.5                                     # 0 unless rwr: true
            self.cold = self.skater & enemy_alive & (self.cold | (spiked & (rng <= self.mar_m))) & (rng <= self.mar_m + self.recommit_m)
            leaf(self.cold, 8, hd(180), torch.where(alt_ft > 16000, C(-10), C(0)), fast)
        disciplined = ~mine | (self.double & (rng <= 0.7 * self.launch_m))
        leaf(can_fire & (rng <= self.launch_m) & disciplined, 3, hd(0), level_to(self.alt_ft), fast, fire=torch.ones_like(todo))
        crank = torch.where(self.crank60, hd(60), hd(30))
        leaf(mine & ~mine_locked & enemy_alive, 4, crank, C(0), mid)
        empty = ~missiles_left & ~mine
        leaf(empty & self.runner, 5, hd(180), C(0), fast)
        leaf(empty, 6, hd(0), level_to(self.alt_ft), fast)
        leaf(todo, 7, hd(0), level_to(self.alt_ft), fast)
        self.node = torch.where(self.red, node, self.node)
        self.last_node = torch.where(self.red, node, self.last_node)
        return act
