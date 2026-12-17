"""
Week 1, step 5 of the 2v2 plan (Notion "편대 BVR 공중전 연구 계획", 3.4 and 5.2): can a wingman's radar keep a missile
guided after its shooter turns away?

Every fight starts 35-40 km apart, flights facing each other (heading error up to 10 deg). The blue flight is unarmed
and flies level at 700 ft/s toward the red lead at each decision. Red, scripted:
  lead     decision 1: launch one missile at blue 1; afterwards either keep pointing at it ("lead supports") or turn
           180 deg away and stay cold ("lead turns cold");
  wingman  keeps pointing at blue 1 the whole time, never launches.
Conditions:
  A  lead supports                                    (missile_support team, link up)   reference
  B  lead turns cold, wingman supports over the link  (missile_support team, link up)
  C  lead turns cold, link down                       (missile_support team, link_loss 1)
  D  lead turns cold, support by the launcher only    (missile_support own)
Functional checks use physics ticks including the terminal tick. Performance differences are descriptive.

    python renders/bvr_team/scripts/check_support.py [fights=512] [decisions=70] [device=cuda:0] [seed=21] [out=directory]
"""
import csv
from pathlib import Path
import os
import sys
import torch

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'envs'))
from bvr_team_env import BVRTeamEnv  # noqa: E402
from models.missile_model import MissileModel  # noqa: E402

opts = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
N, STEPS, DEV = int(opts.get('fights', 512)), int(opts.get('decisions', 70)), opts.get('device', 'cuda:0')
BASE = dict(opponent='self', init_range_km=[35, 40], init_heading_error_deg=10, missiles=[4, 0], obs_noise_std=0.0)
CONDS = {
    'A lead supports': (False, dict(missile_support='team', link_loss=0.0)),
    'B lead turns cold, wingman supports': (True, dict(missile_support='team', link_loss=0.0)),
    'C lead turns cold, link down': (True, dict(missile_support='team', link_loss=1.0)),
    'D lead turns cold, launcher-only support': (True, dict(missile_support='own', link_loss=0.0)),
}


SEED = int(opts.get('seed', 21))
OUT = opts.get('out', os.path.join(HERE, '..', 'results', f'support_seed{SEED}_n{N}_d{STEPS}'))
SOURCES = ('seeker', 'own', 'wing_only', 'unsupported')


class AuditEnv(BVRTeamEnv):
    """Observe only the first episode, before step() can reset its missile slots."""

    def start_audit(self):
        self.owner = torch.arange(self.num_envs, device=self.device) * self.A
        self.slot = self.owner * self.M
        self.active_audit = torch.ones_like(self.slot, dtype=torch.bool)
        self.counts = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.long)
        self.ticks = torch.zeros_like(self.slot)
        self.final = torch.full_like(self.slot, MissileModel.INACTIVE)
        self.reason = torch.zeros_like(self.slot)
        self.first_error = torch.zeros_like(self.slot)
        self.tick = 0

    def _sim_step(self, action):
        slot, owner = self.slot, self.owner
        flying = self.active_audit & (self.missiles.status[slot] == MissileModel.LAUNCHED)
        super()._sim_step(action)
        self.tick += 1
        target = self.slot_tidx[slot]
        own = self.lock[owner, target]
        shared = self.lock[owner + 1, target] & self.link[owner, 0] & self.team_support & self.ally_info
        seeker = self.seeker[slot]
        guided = self.guided[slot]
        wrong = flying & (guided != (seeker | own | shared))
        self.first_error.masked_fill_(wrong & (self.first_error == 0), self.tick)
        # Assign overlapping sources in priority order, so each tick counts once.
        sources = torch.stack((seeker, ~seeker & own, ~seeker & ~own & guided, ~guided), dim=1)
        self.counts += flying[:, None] & sources
        self.ticks += flying
        self.final = torch.where(flying, self.missiles.status[slot], self.final)
        self.reason = torch.where(flying, self.missiles.end_reason[slot], self.reason)


def run(turn, ovr):
    env = AuditEnv(N, 'bvr_team', random_seed=SEED, device=DEV, overrides={**BASE, **ovr})
    env.reset()
    assert env.k == 2 and env.radar
    env.start_audit()
    initial = env.model.s.clone().cpu()
    cfg = env.config
    a = torch.zeros((env.n, 5), dtype=torch.long, device=env.device)
    a[:, 1] = cfg.climb_angles_deg.index(0)
    a[:, 2] = 1
    a[:, 0] = cfg.heading_offsets_deg.index(0)
    sampled = torch.zeros_like(env.active_audit)
    for i in range(STEPS):
        a[env.owner, 3] = int(i == 0)
        if i and turn:
            a[env.owner, 0] = cfg.heading_offsets_deg.index(180)
        _, _, done, *_ = env.step(a)
        sampled |= env.active_audit & env.seeker[env.slot]
        env.active_audit &= ~done.reshape(N, env.A)[:, 0]
    data = dict(status=env.final, reason=env.reason, ticks=env.ticks,
                reset=~env.active_audit, sampled=sampled, last_status=env.missiles.status[env.slot],
                first_error=env.first_error, **dict(zip(SOURCES, env.counts.T)))
    return initial, {key: value.cpu() for key, value in data.items()}


def report(results):
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    lines = [f'seed={SEED} fights={N} decisions={STEPS} device={DEV}',
             'Shares per launch, priority seeker > own > wing_only > unsupported']
    errors = []
    reference = None
    wing_seen = False
    reasons = {v: k for k, v in vars(MissileModel).items() if k.startswith('R_')}
    for name, (initial, d) in results:
        key = name[0]
        if reference is None:
            reference = initial
        if not torch.equal(reference, initial):
            errors.append(f'{key} initial states differ')
        with (out / f'{key}.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['fight', *d])
            writer.writerows((i, *row) for i, row in enumerate(zip(*(v.tolist() for v in d.values()))))
        status = d['status']
        launched = status != MissileModel.INACTIVE
        acquired = d['seeker'] > 0
        hit = status == MissileModel.HIT
        pending = status == MissileModel.LAUNCHED
        miss = status == MissileModel.MISS
        lines.append(f'{name}: unlaunched={(~launched).sum()} hit={hit.sum()} miss={miss.sum()} '
                     f'pending={pending.sum()} resets={d["reset"].sum()} '
                     f'final_status_changed={(status != d["last_status"]).sum()} '
                     f'seeker_sampling_diffs={(acquired != d["sampled"]).sum()}')
        if (hit | pending | miss).sum() != N or not torch.equal(d['ticks'], sum(d[s] for s in SOURCES)):
            errors.append(f'{key} incomplete launches or inconsistent tick totals')
        bad = d['first_error'].nonzero().flatten()
        if len(bad):
            errors.append(f'{key} fight={bad[0]} tick={d["first_error"][bad[0]]} guidance mismatch')
        if not launched.any():
            continue
        shares = {s: (d[s][launched] / d['ticks'][launched]).mean().item() for s in SOURCES}
        lines.append(f'  acquired={acquired[launched].float().mean():.5f} hit={hit[launched].float().mean():.5f} '
                     + ' '.join(f'{s}={v:.5f}' for s, v in shares.items()))
        for i in miss.nonzero().flatten()[:10].tolist():
            lines.append(f'  miss fight={i} {reasons[int(d["reason"][i])]}')
        if key == 'B':
            wing_seen = shares['wing_only'] > 0
        if key in 'CD' and shares['wing_only']:
            errors.append(f'{key} unexpected wingman support')
    verdict = 'FAIL' if errors else 'PASS' if wing_seen else 'INCONCLUSIVE'
    lines.extend(errors + [f'Guidance consistency: {verdict}'])
    text = '\n'.join(lines)
    print(text)
    (out / 'summary.txt').write_text(text + '\n')
    return verdict


if __name__ == '__main__':
    if N <= 0 or STEPS <= 0:
        raise SystemExit('fights and decisions must be positive')
    verdict = report((name, run(*args)) for name, args in CONDS.items())
    sys.exit({'PASS': 0, 'FAIL': 1, 'INCONCLUSIVE': 2}[verdict])
