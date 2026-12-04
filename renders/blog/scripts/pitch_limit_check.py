"""
What happens to pitch when the F-16 model keeps pulling up past vertical?

The original 'control' task draws target pitch in +-172 deg (max_pitch_increment 3 rad, start pitch 0).
Pitch in this model is an Euler angle; its rates divide by cos(pitch) (F16_dynamics.py, xdot[:, 3] and
xdot[:, 5]), so it cannot be carried past 90 deg. This flies one plane with full pull and full thrust,
stepping the model directly (no termination conditions), and prints pitch, roll and heading every 0.02 s
around vertical: pitch tops out below 90 deg and comes back down while roll and heading flip by ~180 deg,
like latitude past the North Pole.

Run from the repo root:  python renders/blog/scripts/pitch_limit_check.py
"""
import contextlib
import io
import math
import sys

import torch

sys.path.insert(0, '.')
from envs.control_env import ControlEnv

with contextlib.redirect_stdout(io.StringIO()):
    env = ControlEnv(num_envs=1, config='control', model='F16', random_seed=0, device='cpu')
    env.reset()
m = env.model
a = torch.tensor([[1.0, -1.0, 0.0, 0.0]])  # thrust max, elevator -1 = full pull, aileron and rudder neutral

for k in range(1, 61):  # 60 x 0.02 s = 1.2 s
    m.update(a)
    if k >= 30:
        roll, pitch, hdg = (math.degrees(x.item()) for x in m.get_posture())
        print(f't={k * 0.02:4.2f}s  pitch {pitch:6.1f}  roll {roll:7.1f}  heading {hdg:7.1f}')
