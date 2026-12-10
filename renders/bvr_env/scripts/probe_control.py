"""
Does the control policy follow the BVR env's commands? No training involved.

Each aircraft holds one fixed command for 60 s (no missiles are launched); every combination of heading
offset, climb angle and speed runs side by side. The script reports how many aircraft leave the flight
limits (and which limit), and how well climb angle and speed are held.
    python renders/bvr_env/scripts/probe_control.py [config] [key=value ...]     (values override the config, as YAML)

A fight restarts as soon as an aircraft is lost, so losses are counted where they happen (BVREnv._lose),
and each row is "aircraft lost per 100 aircraft-minutes flown".
"""
import itertools
import os
import sys
import torch
import yaml
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', '..'))
sys.path.insert(0, ROOT)
from envs.bvr_env import BVREnv, ned_velocity, FT, MACH  # noqa: E402

DEV = 'cuda:0'
CONFIG = next((x for x in sys.argv[1:] if '=' not in x), 'bvr_selfplay')
OVERRIDES = {k: yaml.safe_load(v) for k, v in (x.split('=', 1) for x in sys.argv[1:] if '=' in x)}
PER = 100                                                                   # fights per combination (2 aircraft each)
probe = BVREnv(num_envs=1, config=CONFIG, device=DEV, overrides=OVERRIDES).config
COMBOS = list(itertools.product((0, 90, 180), (min(probe.climb_angles_deg), 0, max(probe.climb_angles_deg)), probe.speeds_fps))
env = BVREnv(num_envs=PER * len(COMBOS), config=CONFIG, random_seed=0, device=DEV, overrides=OVERRIDES)
cfg = env.config

combo = torch.arange(len(COMBOS), device=DEV).repeat_interleave(2 * PER)    # which combination each aircraft flies
a = torch.zeros((env.n, 4), dtype=torch.long, device=DEV)
for i, (h, c, v) in enumerate(COMBOS):
    a[combo == i, 0] = cfg.heading_offsets_deg.index(h)
    a[combo == i, 1] = cfg.climb_angles_deg.index(c)
    a[combo == i, 2] = cfg.speeds_fps.index(v)
cmd_climb = torch.tensor([float(c) for _, c, _ in COMBOS], device=DEV)[combo]
cmd_speed = torch.tensor([float(v) for _, _, v in COMBOS], device=DEV)[combo]

LIMITS = ('too fast', 'too slow', 'altitude', 'AoA/sideslip', 'g')
lost = torch.zeros((len(COMBOS), len(LIMITS)), device=DEV)
lose = env._lose


def counting_lose(mask, cause):
    if cause == 2 and mask.any():
        s = env.model.s
        speed = s[:, 6] * FT / MACH
        alpha, beta = torch.rad2deg(s[:, 7]), torch.rad2deg(s[:, 8])
        which = torch.stack((speed >= cfg.max_velocity, speed <= cfg.min_velocity, s[:, 2] < cfg.altitude_limit,
                             (alpha < cfg.min_alpha) | (alpha > cfg.max_alpha) | (beta < cfg.min_beta) | (beta > cfg.max_beta)), -1)
        which = torch.cat((which, ~which.any(dim=1, keepdim=True)), dim=1)   # none of the above = the g limit
        lost.index_add_(0, combo[mask], which[mask].float())
    lose(mask, cause)


env._lose = counting_lose
err_climb, err_speed, samples = (torch.zeros(len(COMBOS), device=DEV) for _ in range(3))
age = torch.zeros(env.n, device=DEV)
for k in range(60):
    env.step(a)
    age = torch.where((env.outcome != 0).repeat_interleave(2), torch.zeros_like(age), age + 1)
    s = env.model.s
    settled = (age >= 20).float()             # 20 s or more after the command was given
    err_climb.index_add_(0, combo, settled * (torch.rad2deg(torch.asin(ned_velocity(s)[:, 2] / s[:, 6])) - cmd_climb).abs())
    err_speed.index_add_(0, combo, settled * (s[:, 6] - cmd_speed).abs())
    samples.index_add_(0, combo, settled)

minutes = 2 * PER * 60 / 60.0
print(f"config {CONFIG} {OVERRIDES or ''}; lost = aircraft per 100 aircraft-minutes, by the limit they broke\n")
print(f"{'heading':>8s} {'climb':>6s} {'speed':>6s} | {'lost':>6s} | " + ' '.join(f"{n:>12s}" for n in LIMITS) + f" | {'climb err':>10s} {'speed err':>10s}")
for i, (h, c, v) in enumerate(COMBOS):
    row = lost[i] / minutes * 100
    print(f"{h:8d} {c:6d} {v:6d} | {row.sum():6.1f} | " + ' '.join(f"{x:12.1f}" for x in row.tolist())
          + f" | {err_climb[i] / samples[i].clamp(min=1):6.1f} deg {err_speed[i] / samples[i].clamp(min=1):6.0f} ft/s")
print(f"\nall commands together: {lost.sum() / (minutes * len(COMBOS)) * 100:.1f} aircraft lost per 100 aircraft-minutes")
print("heading = offset from the direction of the enemy (deg); climb = commanded climb angle (deg); speed in ft/s.")
print("climb/speed error: average from 20 s after the command on (the altitude protection limits the climb angle near the floor and ceiling).")
