# safe_ar10_caps: setup and predictions before training (2026-11-17)

Experiment 3 is safe_ar10 plus CAPS smoothness regularization in the PPO loss. Env, reward, seed,
decision rate (0.2 s) and budget are unchanged.
- Code: `algorithms/ppo/ppo_trainer.py` (`caps_losses`), `algorithms/ppo/ppo_actor.py` (`action_mean`), flags in `config.py`.
- The flags default to off.

## Why (data from renders/safe_ar10/chatter_cause.txt)

- Surface motion does not depend on tracking error: the summed (du/du_max)^2 is ~2.4 at 5-15, 15-45 and 45+ deg of error.
- In deterministic eval, the ar10 policy's command changes by RMS 1.2 (elevator), 1.06 (aileron) and 1.02 (rudder)
  per decision, in [-1, 1] units. That is about a third to two thirds of the full surface range every 0.2 s.
  Sum of squared change: 3.85.

## Weight calibration (one PPO update from the safe_ar10 policy, both weights equal)

| Weight | PPO ratio | CAPS gradient / PPO gradient | Temporal loss (avg over the update) |
|---|---|---|---|
| 0 | 1.002 | - | (3.85 at start) |
| 0.01 | 1.001 | 0.10 | 3.05 |
| 0.03 | 0.998 | 0.26 | 2.53 |
| 0.1 | 0.897 | 0.55 | 0.62 (overrides PPO) |
| 1 | 0.634 | - | 0.03 (overrides PPO) |

Chosen: 0.03. It has a real pull on the policy and leaves the PPO update intact.

## Predictions (Claude), vs safe_ar10/49

| Metric | safe_ar10/49 | Prediction | Confidence |
|---|---|---|---|
| Command change per decision (sum of squares) | 3.85 | 0.5-2 | medium |
| (du/du_max)^2 el/ail/rud | 0.90/0.77/0.75 | 0.5-0.8 | low |
| Reversals/s | 3.2/2.2/2.3 | 1-3 | medium |
| Success | 99.3% | 95-99% | medium |
| Time to success | 9.4 s | 9.5-11 s | low |
| AoA / G / beta / energy | 5.6% / 0.04% / 2.67 deg / 1571 ft | about the same | low |

Reasoning for the surface-movement prediction: the elevator travels 12 deg in 0.2 s. A command change needs to fall
below ~0.5 in [-1, 1] units (12 deg) before the surface stops moving partway through a decision. So the
command change can shrink a lot before (du/du_max)^2 drops.

## Status: not trained (2026-11-17)

The user decided not to spend 70 min on a method predicted to cut surface movement only a little.
A no-training probe of structural filters (`probe_filters.txt`) showed much larger cuts, so Experiment 3 became
the command low-pass filter (`renders/safe_ar10_lp/`). The CAPS code stays in the trainer, off by default.
