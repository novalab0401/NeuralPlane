"""
Shared by lag_side.py (run in LAG's process) and np_side.py (NeuralPlane's): numpy only, so both import it the same.
"""
import numpy as np

NVEC = (41, 41, 41, 30)
# what each side records every decision, besides obs / reward / done
STATE_KEYS = ('lat_rad', 'lon_rad', 'h_ft', 'phi', 'theta', 'psi', 'u_fps', 'v_fps', 'w_fps', 'p', 'q', 'r',
              'target_heading', 'target_alt_ft', 'target_u_mps', 'sim_time', 'elevator_pos_rad', 'aileron_pos_rad',
              'rudder_pos_rad', 'thrust_lbs', 'nz')


def open_loop_actions(seed, env_index, steps):
    """A fixed action sequence per (seed, env): each of the four indices does a random walk (steps of -2..2 every
    decision, a new level held 1-5 s now and then), aileron / rudder around the middle, elevator a little nose up,
    throttle over its whole range, so the aircraft turns, climbs, dives and changes speed without leaving the sky at
    once. Both simulators get exactly these."""
    g = np.random.default_rng([seed, env_index])
    out = np.zeros((steps, 4), dtype=np.int64)
    lo = np.array([12, 14, 16, 0])
    hi = np.array([28, 24, 24, 29])
    x = np.array([20, 19, 20, 20])
    hold = 0
    for t in range(steps):
        if hold > 0:
            hold -= 1
        elif g.random() < 0.05:
            x = g.integers(lo, hi + 1)
            hold = int(g.integers(5, 26))
        else:
            x = np.clip(x + g.integers(-2, 3, size=4), lo, hi)
        out[t] = x
    return out
