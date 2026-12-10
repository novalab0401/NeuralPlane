"""
Where do lag_f16 and LAG part in each fight? Flies the same fights on both (all recorded), and for each fight reports
the first red decision (heading / climb / speed; launch is ignored, red has no missiles in dodge) that differs, the
gap and bank difference just before it, and the largest gap. Saves the traces (pickle) for later looks.
    python renders/lag_transfer/robust/scripts/branch_scan.py <config> <exp>/<ep> <out.pkl> [fights=40] [stick=0]
"""
import math, os, pickle, sys, types
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', 'scripts'))
import compare_fights as cf, acmi  # noqa: E402
import yaml  # noqa: E402

CONFIG, SPEC, OUT = sys.argv[1:4]
opts = dict(a.split('=', 1) for a in sys.argv[4:] if '=' in a)
FIGHTS = int(opts.get('fights', 40))
args = types.SimpleNamespace(config=CONFIG, pilot=SPEC, fights=FIGHTS, seed=3, acmi=FIGHTS, plot3d=0, video=0,
                             stick=float(opts.get('stick', 0)))
a = cf.fight('nlplant', args, {'aircraft_model': 'lag_f16'})
b = cf.fight('jsbsim', args, {'aircraft_model': 'lag_f16'})
pickle.dump({'lag_f16': a['trace'], 'jsbsim': b['trace']}, open(OUT, 'wb'))
cfg = yaml.safe_load(open(os.path.join(cf.ROOT, 'envs', 'configs', CONFIG + '.yaml')))
CONT = cfg.get('action_mode') == 'continuous'
CMAX = max(abs(c) for c in cfg['climb_angles_deg'])
VLO, VHI = min(cfg['speeds_fps']), max(cfg['speeds_fps'])


def differs(x, y):
    """Discrete: any of heading / climb / speed option differs. Continuous: the command differs by more than 5 deg of
    heading, 2 deg of climb or 20 ft/s of speed (the thresholds of decision_sensitivity.py)."""
    if not CONT:
        return not np.array_equal(x[:3], y[:3])
    g = cmd_gap(x, y)
    return g[0] > 5 or g[1] > 2 or g[2] > 20


def cmd_gap(x, y):
    x, y = np.clip(np.asarray(x, float), -1, 1), np.clip(np.asarray(y, float), -1, 1)
    dh = abs((x[0] - y[0]) * 180 + 180) % 360 - 180      # heading offsets +179 and -179 deg are 2 deg apart
    return np.array([abs(dh), abs(x[1] - y[1]) * CMAX, abs(x[2] - y[2]) / 2 * (VHI - VLO)])


rows, cmax = [], np.zeros(3)
for k in range(FIGHTS):
    A, B = acmi.cut_first_fight(a['trace'], k), acmi.cut_first_fight(b['trace'], k)
    n = min(len(A), len(B))
    r = 2 * k
    first = next((i for i in range(n) if differs(A[i]['action'][r], B[i]['action'][r])), None)
    if CONT:
        both = [i for i in range(n) if A[i]['alive'][r] and B[i]['alive'][r]]
        if both:
            cmax = np.maximum(cmax, np.max([cmd_gap(A[i]['action'][r], B[i]['action'][r]) for i in both], 0))
    gaps = [float(np.linalg.norm(A[i]['pos'][r] - B[i]['pos'][r])) for i in range(n) if A[i]['alive'][r] and B[i]['alive'][r]]
    gmax = max(gaps) if gaps else float('nan')
    if first is not None:
        j = max(first - 1, 0)
        dphi = abs((math.degrees(A[j]['att'][r][0] - B[j]['att'][r][0]) + 180) % 360 - 180)
        rows.append((k, A[first]['t'], float(np.linalg.norm(A[j]['pos'][r] - B[j]['pos'][r])), dphi, gmax))
    else:
        rows.append((k, None, None, None, gmax))
print(f'{CONFIG} {SPEC} stick={args.stick}: first differing red decision per fight (t s, gap m and bank diff deg just before), largest red gap m')
for k, t, g, d, m in sorted(rows, key=lambda x: -x[4]):
    print(f'  fight {k:2d}: ' + (f'branch at {t:6.1f} s, gap {g:7.2f} m, bank diff {d:7.3f} deg' if t is not None else 'no different decision') + f' | largest gap {m:8.1f} m')
print(f'fights with a differing decision: {sum(r[1] is not None for r in rows)} of {FIGHTS}'
      + (' (continuous: a command differing by > 5 deg heading, 2 deg climb or 20 ft/s)' if CONT else ''))
if CONT:
    print(f'largest red command difference over all fights: heading {cmax[0]:.3f} deg, climb {cmax[1]:.3f} deg, speed {cmax[2]:.3f} ft/s')
