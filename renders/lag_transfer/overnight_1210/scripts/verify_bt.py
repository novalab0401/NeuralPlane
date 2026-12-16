"""
Independent check of the behaviour tree (envs/bvr_bt.py) on a recorded fight set (fight_record60.py with pilot bt;
2026-12-10, WORKLOG section 21). From the observation each aircraft had at each decision and the traits it drew, the
leaf the tree SHOULD pick is recomputed here in plain numpy, written from the tree's specification (priority order
Defend > Shoot > Support > Winchester > Intercept), then compared with
  1) the leaf the tree recorded,
  2) the option it commanded (heading offset relative to the enemy, climb, speed),
  3) the launches: every missile an aircraft launched must come from a Shoot decision, and every Shoot decision the
     env allowed must launch.
Only decisions inside each env's first fight, with the aircraft alive, are checked.

usage: python verify_bt.py renders/lag_transfer/video3d/rec60_bvr_attack_bt_bt_..npz
"""
import sys
import numpy as np

NAMES = ('last_ditch', 'notch', 'drag', 'shoot', 'support', 'winchester_run', 'winchester_press', 'intercept', 'skate')


def expected_leaf(o, T):
    warned, m_rng = o[21] > 0.5, o[24] * 20000
    can_fire, rng = o[9] > 0.5, o[15] * 50000
    missiles_left, enemy_alive = o[8] > 1e-6, o[10] > 0.5
    mine, mine_locked = o[28] > 0.5, o[30] > 0.5
    if warned and m_rng <= T['defend_m']:
        if m_rng <= T['last_m']:
            return 0
        return 1 if T['beamer'] else 2
    disciplined = (not mine) or (T['double'] and rng <= 0.7 * T['launch_m'])
    if can_fire and rng <= T['launch_m'] and disciplined:
        return 3
    if mine and not mine_locked and enemy_alive:
        return 4
    if (not missiles_left) and (not mine):
        return 5 if T['runner'] else 6
    return 7


def main(path):
    d = np.load(path)
    names = [str(x) for x in d['btnodes']]
    assert tuple(names[:8]) == NAMES[:8], names
    H, C, V = list(d['heading_offsets_deg']), list(d['climb_angles_deg']), list(d['speeds_fps'])
    dobs, dstep, node, act, mstat = d['dobs'], d['dstep'], d['btnode'], d['act'], d['mstat']
    alive, end = d['alive'], d['end_step']
    M = int(d['M'])
    n = node.shape[1]
    traits = [{k[3:]: d[k][r] for k in d.files if k.startswith('bt_')} for r in range(n)]
    checked = mism = 0
    bad_head = bad_speed = 0
    conf = np.zeros((9, 9), int)                     # expected x recorded
    examples = []
    launch_from_shoot = launch_other = shoot_allowed = shoot_allowed_launched = 0
    defend_with_shot = defend_total = 0
    for di in range(len(dstep) - 1):
        i0, i1 = dstep[di], dstep[di + 1]                     # sim steps of this decision: [i0, i1)
        for r in range(n):
            k = r // 2
            if i1 > end[k] or not alive[i0, r] or (i0 > 0 and not alive[i0 - 1, r]):
                continue
            o, T = dobs[di, r], traits[r]
            e, g = expected_leaf(o, T), int(node[i0, r])
            checked += 1
            conf[e, g] += 1
            if e != g:
                mism += 1
                if len(examples) < 8:
                    examples.append(f'  fight {k} {"red" if r % 2 == 0 else "blue"} t={i0 * float(d["dt"]):.1f}s expected {NAMES[e]} got {NAMES[g] if g >= 0 else "-"}'
                                    f' | warned {o[21]:.0f} m_rng {o[24] * 20:.1f}km rng {o[15] * 50:.1f}km can_fire {o[9]:.0f} mine {o[28]:.0f}')
            # commanded heading option for this leaf (side = which side the enemy is on: obs 11 >= 0 -> turn negative)
            hd_cmd = H[int(act[i0, r, 0])]
            side = -1 if o[11] >= 0 else 1
            want = {0: 135, 1: 90, 2: 180, 3: 0, 4: 60 if T['crank60'] else 30, 5: 180, 6: 0, 7: 0}[g] if g >= 0 else None
            if want is not None:
                ok = abs(hd_cmd) == want if want in (0, 180) else hd_cmd == side * want
                bad_head += not ok
                spd_want = len(V) - 2 if g == 4 else len(V) - 1
                bad_speed += int(act[i0, r, 2]) != max(spd_want, 0)
            # launches during this decision by aircraft r
            sl = slice(r * M, (r + 1) * M)
            before = mstat[i0 - 1, sl] if i0 > 0 else np.full(M, -1)          # every slot is empty at the start
            launched = ((before == -1) & (mstat[min(i1, len(mstat)) - 1, sl] != -1)).any()
            if g == 3 and o[9] > 0.5:
                shoot_allowed += 1
                shoot_allowed_launched += bool(launched)
            if launched:
                if g == 3:
                    launch_from_shoot += 1
                else:
                    launch_other += 1
            if g in (0, 1, 2):
                defend_total += 1
                defend_with_shot += bool(o[9] > 0.5 and o[15] * 50000 <= T['launch_m'])
    print(f'{path}')
    print(f'decisions checked {checked}: recorded leaf == recomputed leaf for {checked - mism} ({1 - mism / max(checked, 1):.4f}); mismatches {mism}')
    for x in examples:
        print(x)
    print(f'commanded heading option wrong for its leaf: {bad_head}; speed option wrong: {bad_speed}')
    print(f'launches: from a Shoot decision {launch_from_shoot}, from any other leaf {launch_other}; '
          f'Shoot decisions with can_fire {shoot_allowed}, of which launched {shoot_allowed_launched}')
    print(f'Defend decisions while the enemy was inside my own launch range with a shot available: {defend_with_shot} of {defend_total} '
          f'({defend_with_shot / max(defend_total, 1):.2f})  <- Defend outranks Shoot')
    print('leaf share (recorded): ' + ', '.join(f'{NAMES[j]} {conf[:, j].sum() / checked:.3f}' for j in range(8)))


if __name__ == '__main__':
    main(sys.argv[1])
