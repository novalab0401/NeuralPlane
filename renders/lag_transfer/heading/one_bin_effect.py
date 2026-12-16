"""How much is one action bin of LAG's HeadingTask? (user question 2026-12-15)

Part 1 reads the saved LAG rollouts (results/t13/lag_*.npz, seeds 1000-1199) and reports how many bins the trained
policy itself moves each axis from one 0.2 s decision to the next.

Part 2 flies LAG's own JSBSim F-16 (JSBSim 1.1.10 + LAG f16.xml, fbw-override 0 as in HeadingTask) from level flight
at 22,000 ft and three speeds. After 5 s of neutral commands (stick centred, throttle 0.65), one axis gets
+1 or +5 bins:
  'one decision': for 0.2 s only, then back to neutral (what one differing decision does);
  'held': for the whole 10 s.
Every flight is compared with the same flight without the change, at 0.2, 1, 5 and 10 s after the change.

    python renders/lag_transfer/heading/one_bin_effect.py
Writes results/one_bin_effect.txt.
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
_argv, sys.argv = sys.argv, sys.argv[:1]
import parity_lag_f16 as P  # noqa: E402
sys.argv = _argv

AX = ('aileron', 'elevator', 'rudder', 'throttle')
PROP = {'aileron': 'fcs/aileron-cmd-norm', 'elevator': 'fcs/elevator-cmd-norm', 'rudder': 'fcs/rudder-cmd-norm',
        'throttle': 'fcs/throttle-cmd-norm'}
STEP = {'aileron': 0.05, 'elevator': 0.05, 'rudder': 0.05, 'throttle': 0.5 / 29}
NEUTRAL = {'aileron': 0.0, 'elevator': 0.0, 'rudder': 0.0, 'throttle': 0.65}
SETTLE, AFTER = 5.0, 10.0
MARKS = (0.2, 1.0, 5.0, 10.0)
OUT = os.path.join(HERE, 'results', 'one_bin_effect.txt')
lines = []


def say(s=''):
    print(s)
    lines.append(s)


def part1():
    A = np.concatenate([np.load(f)['action'][:, :1000] for f in sorted(glob.glob(os.path.join(HERE, 'results/t13/lag_*.npz')))])
    D = np.abs(np.diff(A.astype(int), axis=1))
    say('Part 1. The trained policy in LAG (seeds 1000-1199, 200 flights x 1000 decisions): bins moved per 0.2 s decision')
    say('  axis     | decisions that change | mean change (all decisions) | median change when it changes | 5-95% of chosen bins')
    for k, a in enumerate(AX):
        d = D[:, :, k]
        lo, hi = np.percentile(A[:, :, k], [5, 95])
        say(f'  {a:8s} | {np.mean(d > 0):6.1%}                | {d.mean():5.2f} bins                   | '
            f'{np.median(d[d > 0]):4.0f} bins                        | {lo:.0f}-{hi:.0f}')
    say(f'  any axis changes in {np.mean(D.max(-1) > 0):.1%} of decisions')
    say()


def fly(speed, axis=None, bins=0, held=False):
    f = P.jsb(22000.0, speed, 0.0)
    f['fcs/fbw-override'] = 0.0
    n_settle, n_after = round(SETTLE * 60), round(AFTER * 60)
    rec = []
    for i in range(n_settle + n_after):
        cmd = dict(NEUTRAL)
        j = i - n_settle
        if axis is not None and j >= 0 and (held or j < 12):
            cmd[axis] += bins * STEP[axis]
        for a in AX:
            f[PROP[a]] = cmd[a]
        f.run()
        if j >= 0:
            rec.append([j + 1, f['attitude/phi-deg'], f['attitude/psi-deg'], f['position/h-sl-ft'],
                        f['position/lat-geod-rad'], f['position/long-gc-rad'], f['velocities/p-rad_sec'] * 57.29578,
                        f['velocities/q-rad_sec'] * 57.29578, f['accelerations/n-pilot-z-norm'], f['velocities/vt-fps'],
                        f['propulsion/engine/thrust-lbs'], f['aero/beta-deg'], f['velocities/mach']])
    return np.array(rec)


def gapft(a, b):
    R = 20925646.3
    dn = (a[:, 4] - b[:, 4]) * R
    de = (a[:, 5] - b[:, 5]) * R * np.cos(a[:, 4])
    return np.sqrt(dn ** 2 + de ** 2 + (a[:, 3] - b[:, 3]) ** 2)


def part2():
    say('Part 2. LAG JSBSim F-16 at 22,000 ft, fbw-override 0: one axis +bins against the same flight without it')
    say('  columns at 0.2 / 1 / 5 / 10 s after the change; "peak" = largest difference over the 10 s')
    for speed in (480.0, 780.0, 1160.0):
        base = fly(speed)
        say(f'\n  start speed {speed:.0f} ft/s (Mach {base[0, 12]:.2f})')
        for held in (False, True):
            say(f'   {"held for 10 s" if held else "one decision (0.2 s), then back"}:')
            for axis in AX:
                for bins in (1, 5):
                    r = fly(speed, axis, bins, held)
                    idx = [round(m * 60) - 1 for m in MARKS]
                    dphi = r[:, 1] - base[:, 1]
                    dpsi = (r[:, 2] - base[:, 2] + 180) % 360 - 180
                    dh = r[:, 3] - base[:, 3]
                    dpos = gapft(r, base)
                    dp = np.abs(r[:, 6] - base[:, 6]).max()
                    dnz = np.abs(r[:, 8] - base[:, 8]).max()
                    dv = r[:, 9] - base[:, 9]
                    dT = np.abs(r[:, 10] - base[:, 10]).max()
                    dbeta = np.abs(r[:, 11] - base[:, 11]).max()
                    f = lambda x: ' / '.join(f'{x[i]:+8.2f}' for i in idx)
                    say(f'    {axis:8s} +{bins} bin{"s" if bins > 1 else " "}: bank {f(dphi)} deg | heading {f(dpsi)} deg | '
                        f'alt {f(dh)} ft | position {" / ".join(f"{dpos[i]:8.1f}" for i in idx)} ft | '
                        f'speed {f(dv)} ft/s | peak roll rate {dp:6.2f} deg/s, nz {dnz:5.2f} g, sideslip {dbeta:5.2f} deg, '
                        f'thrust {dT:7.0f} lb')


if __name__ == '__main__':
    part1()
    part2()
    with open(OUT, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('wrote', OUT)
