"""
Fit force-coefficient corrections that make NeuralPlane's F-16 fly like LAG's JSBSim F-16.

Both aircraft are flown by F16FlightControl with the same random heading / climb-angle / speed commands, the kind
the BVR policy gives, from the same random starts. Every few steps the body-axis force coefficients Cx (forward) and
Cz (down) are recorded with the angle of attack and Mach number. Averaged in AoA x Mach bins, LAG minus NeuralPlane
is the correction, added to NeuralPlane's coefficients (F16Dynamics.aero_delta). Because the correction changes how
NeuralPlane flies, it is refitted on fresh NeuralPlane flights a few times. NeuralPlane flies with the F100 engine.

    python renders/lag_transfer/scripts/fit_aero.py [gear_down=true|false]     (default false: gear up)
Writes envs/models/F16/lag_match/aero_gear_<down|up>.json and renders/lag_transfer/fit_aero_gear_<..>.txt / .png.
"""
import json
import math
import os
import sys
import torch
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'envs'))
from models.F16_model import F16Model  # noqa: E402
from models.jsbsim_f16_model import JSBSimF16Model  # noqa: E402
from models.F16.F16_fcs import F16FlightControl  # noqa: E402
from utils.utils import parse_config  # noqa: E402

for f in ('Regular', 'Bold'):
    font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{f}.ttc')
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})
SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
MACH_COLORS = ['#86b6ef', '#3987e5', '#1c5cab', '#0d366b']     # one hue, light to dark = low to high Mach

ARGS = {k: yaml.safe_load(v) for k, v in (x.split('=', 1) for x in sys.argv[1:] if '=' in x)}
GEAR_DOWN = ARGS.get('gear_down', False)
TAG = 'gear_down' if GEAR_DOWN else 'gear_up'
N, SECONDS, EVERY_S = 240, 150.0, 0.05
ALPHA = [float(a) for a in range(-4, 27, 2)]                       # bin centres, deg
MACH = [round(0.30 + 0.05 * i, 2) for i in range(14)]             # 0.30 .. 0.95
MIN_SAMPLES = 40
ITERATIONS = 3


def schedule(seed):
    """Random commands for every aircraft: a new target every 3-10 s."""
    g = torch.Generator().manual_seed(seed)
    starts = dict(alt=12000 + 24000 * torch.rand(N, generator=g), vt=500 + 350 * torch.rand(N, generator=g))
    plan = []
    t = torch.zeros(N)
    while bool((t < SECONDS).any()):
        plan.append((t.clone(), (torch.rand(N, generator=g) - 0.5) * 2 * math.pi,
                     torch.tensor([-20.0, -10.0, 0.0, 0.0, 10.0, 20.0])[torch.randint(0, 6, (N,), generator=g)],
                     450 + 400 * torch.rand(N, generator=g)))
        t = t + 3 + 7 * torch.rand(N, generator=g)
    return starts, plan


def fly(kind, correction=None, seed=0):
    cfg = parse_config('bvr_selfplay')
    cfg.gear_down = GEAR_DOWN
    if kind == 'nlplant':
        cfg.engine_model = 'f100'
    model = JSBSimF16Model(cfg, N, 'cpu') if kind == 'jsbsim' else F16Model(cfg, N, 'cpu', None)
    if kind == 'nlplant':
        model.dynamics.aero_delta = correction
        model.dynamics.capture = True
    starts, plan = schedule(seed)
    s = torch.zeros((N, 12))
    s[:, 2], s[:, 6] = starts['alt'], starts['vt']
    model.set_state(torch.ones(N, dtype=torch.bool), s, torch.zeros((N, 5)))
    fcs = F16FlightControl(N, 'cpu', model.dt)
    heading, climb, speed = torch.zeros(N), torch.zeros(N), starts['vt'].clone()
    every = round(EVERY_S / model.dt)
    rec = {k: [] for k in ('alpha', 'mach', 'Cx', 'Cz')}
    alive = torch.ones(N, dtype=torch.bool)
    with torch.no_grad():
        for k in range(round(SECONDS / model.dt)):
            t = k * model.dt
            for t0, dh, c, v in plan:                      # commands whose start time has come this step
                start = (t0 <= t) & (t0 > t - model.dt)
                heading = torch.where(start, model.s[:, 5] + dh, heading)
                climb = torch.where(start, torch.deg2rad(c), climb)
                speed = torch.where(start, v, speed)
            model.update(fcs.action(model, heading, climb, speed))
            st = model.s
            alive &= torch.isfinite(st).all(1) & (st[:, 2] > 5000) & (st[:, 6] < 900) & (st[:, 6] > 300)
            if kind == 'jsbsim':
                model.active = alive.clone()
            if (k + 1) % every or t < 5.0:
                continue
            if kind == 'jsbsim':
                qs = model.property('aero/qbar-psf') * 300.0
                sample = dict(alpha=model.property('aero/alpha-deg'), mach=model.property('velocities/mach'),
                              Cx=model.property('forces/fbx-aero-lbs') / qs, Cz=model.property('forces/fbz-aero-lbs') / qs)
            else:
                last = model.dynamics.last
                sample = dict(alpha=last['alpha'], mach=last['mach'], Cx=last['Cx'], Cz=last['Cz'])
            for key in rec:
                rec[key].append(torch.where(alive, sample[key], torch.full_like(sample[key], float('nan'))))
    return {k: torch.cat(v) for k, v in rec.items()}


def binned(data):
    """Mean Cx and Cz and the sample count in each AoA x Mach bin."""
    a = torch.tensor(ALPHA)
    m = torch.tensor(MACH)
    ok = torch.isfinite(data['alpha']) & torch.isfinite(data['Cx'])
    ia = ((data['alpha'][ok] - a[0] + 1.0) / 2.0).floor().long()       # bins 2 deg wide around the centres
    im = ((data['mach'][ok] - m[0] + 0.025) / 0.05).floor().long()
    inside = (ia >= 0) & (ia < len(a)) & (im >= 0) & (im < len(m))
    flat = ia[inside] * len(m) + im[inside]
    count = torch.zeros(len(a) * len(m)).index_add_(0, flat, torch.ones(len(flat)))
    mean = {}
    for key in ('Cx', 'Cz'):
        total = torch.zeros(len(a) * len(m)).index_add_(0, flat, data[key][ok][inside])
        mean[key] = (total / count.clamp(min=1)).reshape(len(a), len(m))
    return mean, count.reshape(len(a), len(m))


def fill(table, valid):
    """Bins without enough data take the value of the nearest bin that has it (in bin steps)."""
    idx = valid.nonzero()
    out = table.clone()
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            if not valid[i, j]:
                d = (idx[:, 0] - i).abs() + (idx[:, 1] - j).abs()
                k = idx[d.argmin()]
                out[i, j] = table[k[0], k[1]]
    return out


def main():
    lines = [f'LAG F-16 with the landing gear {"down (as LAG flies it)" if GEAR_DOWN else "up"}; {N} aircraft x {SECONDS:.0f} s each side']
    print(lines[0])
    j_mean, j_count = binned(fly('jsbsim'))
    dCx, dCz = torch.zeros(len(ALPHA), len(MACH)), torch.zeros(len(ALPHA), len(MACH))
    for it in range(ITERATIONS + 1):
        corr = None if it == 0 else dict(alpha=torch.tensor(ALPHA), mach=torch.tensor(MACH), dCx=dCx, dCz=dCz)
        n_mean, n_count = binned(fly('nlplant', corr))
        both = (j_count >= MIN_SAMPLES) & (n_count >= MIN_SAMPLES)
        w = torch.minimum(j_count, n_count) * both
        rms = lambda key: float(((j_mean[key] - n_mean[key]) ** 2 * w).sum() / w.sum()) ** 0.5
        msg = (f'pass {it}: {"no correction" if it == 0 else "with correction"}: bins with data on both sides {int(both.sum())}, '
               f'remaining difference (RMS over samples) Cx {rms("Cx"):.4f}, Cz {rms("Cz"):.4f}')
        print(msg)
        lines.append(msg)
        if it == ITERATIONS:
            break
        dCx = fill(dCx + torch.where(both, j_mean['Cx'] - n_mean['Cx'], torch.zeros_like(dCx)), both | (dCx != 0))
        dCz = fill(dCz + torch.where(both, j_mean['Cz'] - n_mean['Cz'], torch.zeros_like(dCz)), both | (dCz != 0))

    out_dir = os.path.join(ROOT, 'envs', 'models', 'F16', 'lag_match')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f'aero_{TAG}.json'), 'w') as f:
        json.dump(dict(note=f'Force-coefficient corrections (LAG JSBSim F-16 minus NeuralPlane F-16, landing gear '
                            f'{"down" if GEAR_DOWN else "up"}), fitted by renders/lag_transfer/scripts/fit_aero.py. '
                            f'Rows: angle of attack (deg). Columns: Mach. Cx forward, Cz down (body axes).',
                       alpha=ALPHA, mach=MACH, dCx=dCx.tolist(), dCz=dCz.tolist(),
                       samples_lag=j_count.tolist()), f, indent=1)

    lines.append('')
    lines.append('correction dCx (body x, + = forward) at angle of attack (rows, deg) and Mach (columns):')
    lines.append('   AoA ' + ''.join(f'{m:7.2f}' for m in MACH))
    for i, a in enumerate(ALPHA):
        lines.append(f'{a:6.0f} ' + ''.join(f'{x:7.3f}' for x in dCx[i].tolist()))
    lines.append('correction dCz (body z, + = down, so - = more lift):')
    lines.append('   AoA ' + ''.join(f'{m:7.2f}' for m in MACH))
    for i, a in enumerate(ALPHA):
        lines.append(f'{a:6.0f} ' + ''.join(f'{x:7.3f}' for x in dCz[i].tolist()))
    lines.append('LAG samples per bin (bins under %d on either side were filled from the nearest bin):' % MIN_SAMPLES)
    lines.append('   AoA ' + ''.join(f'{m:7.2f}' for m in MACH))
    for i, a in enumerate(ALPHA):
        lines.append(f'{a:6.0f} ' + ''.join(f'{int(x):7d}' for x in j_count[i].tolist()))
    with open(os.path.join(os.path.dirname(HERE), f'fit_aero_{TAG}.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), facecolor=SURFACE)
    for k, (key, table, title) in enumerate((('dCx', dCx, '앞뒤 힘 보정 dCx (− = 항력 추가)'), ('dCz', -dCz, '양력 보정 −dCz (+ = 양력 추가)'))):
        a = ax[k]
        a.set_facecolor(SURFACE)
        a.set_title(title, loc='left', fontsize=11, color=INK, fontweight='bold')
        a.grid(color=GRID, linewidth=0.8)
        a.tick_params(colors=MUTED, labelsize=8, length=0)
        for side in ('top', 'right', 'left'):
            a.spines[side].set_visible(False)
        a.spines['bottom'].set_color(AXIS)
        for c, mach in zip(MACH_COLORS, (0.5, 0.65, 0.8, 0.9)):
            jm = MACH.index(mach)
            a.plot(ALPHA, table[:, jm], color=c, linewidth=2, marker='o', markersize=4, label=f'마하 {mach}')
        a.axhline(0, color=AXIS, linewidth=1)
        a.set_xlabel('받음각 (도)', fontsize=9, color=INK2)
    ax[0].legend(fontsize=8.5, frameon=False, labelcolor=INK2)
    fig.suptitle(f'NeuralPlane F-16에 더하는 공력 보정 (LAG F-16, 착륙장치 {"내림" if GEAR_DOWN else "올림"})',
                 x=0.012, ha='left', fontsize=13, color=INK, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(os.path.dirname(HERE), f'fit_aero_{TAG}.png'), dpi=140, facecolor=SURFACE)


if __name__ == '__main__':
    main()
