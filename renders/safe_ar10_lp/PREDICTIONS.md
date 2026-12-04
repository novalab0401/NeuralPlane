# safe_ar10_lp: setup and predictions before training (2026-11-17)

Experiment 3 is safe_ar10 plus a command low-pass filter, with the policy trained with the filter in the loop.
- Config: `command_lowpass: 0.3` in `control_realistic_safe_ar10_lp.yaml`, implemented in `env_base._repeat_step`.
- Each 0.2 s decision, the surface commands move 30% of the way to the policy's new command.

## Probe without training (renders/safe_ar10_caps/probe_filters.txt)

The trained safe_ar10 policy was flown with filters it never saw, so these numbers are a pessimistic bound.

| Filter | Success | Time | (du/du_max)^2 el/ail/rud | Reversals/s |
|---|---|---|---|---|
| none | 99.3% | 9.4 s | 0.90/0.77/0.75 | 3.3/2.2/2.4 |
| max change 0.5 per decision | 99.1% | 9.4 s | 0.89/0.54/0.50 | 3.3/0.1/0.1 |
| max change 0.25 | 98.2% | 10.0 s | 0.47/0.29/0.27 | 0/0/0 |
| max change 0.1 | 63.5% | 13.8 s | 0.21/0.12/0.11 | 0/0/0 |
| low-pass 0.5 | 98.9% | 9.2 s | 0.75/0.43/0.37 | 2.2/0.1/0.1 |
| **low-pass 0.3 (chosen)** | 97.9% | 9.5 s | 0.33/0.19/0.15 | 0.1/0/0 |

The env filter was checked against the eval script's filter: obs and surface positions match exactly, and the
reward sum matches to 1.5e-5 over 4 decisions and 2816 envs.

## Predictions (Claude), vs safe_ar10/49

| Metric | safe_ar10/49 | Prediction | Confidence |
|---|---|---|---|
| (du/du_max)^2 el/ail/rud | 0.90/0.77/0.75 | 0.2-0.4 / 0.1-0.25 / 0.1-0.2 | high (structural) |
| Reversals/s | 3.2/2.2/2.3 | < 0.5 | high |
| Success | 99.3% | 97-99.5% | medium (probe was 97.9% without adapting) |
| Time to success | 9.4 s | 9.3-10 s | medium |
| AoA > 25 deg | 5.6% | 3-6% | low (probe showed 3.9%) |

Risk: the policy does not observe the filter state (its previous command). It only sees the surface positions,
which lag behind it, and relies on its GRU memory for the rest.

## Results (2026-11-17; eval_envelope.py ar10/49 lp/49; raw: eval_ar10_49_vs_lp49.txt)

Training: final training reward 132.97 (ar10 87.9). The run included a ~28 min laptop suspend (18:36-19:04) that paused training; no effect on results.

| Metric | safe_ar10/49 | safe_ar10_lp/49 | Prediction | Hit? |
|---|---|---|---|---|
| Success | 99.3% | 100.0% (rounded) | 97-99.5% | no (better) |
| Time to success | 9.4 s | 7.8 s | 9.3-10 s | no (better) |
| (du/du_max)^2 el/ail/rud | 0.90/0.77/0.75 | 0.30/0.22/0.20 | 0.2-0.4/0.1-0.25/0.1-0.2 | yes (rudder at the edge) |
| Reversals/s | 3.2/2.2/2.3 | 0.1/0.0/0.0 | < 0.5 | yes |
| AoA > 25 deg, max | 5.6%, 33.9 | 6.8%, 31.4 | 3-6% | no (slightly higher) |
| Nz outside +9/-3 g, range | 0.04%, -7.8~10.5 | 0.00%, -3.3~9.0 | - | |
| beta RMS, abs>5 | 2.67, 6.4% | 2.06, 3.5% | - | |
| Energy lost/episode | 1571 ft | 1342 ft | - | |
| Episodes in 3000 steps | 5489 | 6960 | | |

## Whole progression (same eval: control_realistic task, seed 42, 1000 envs x 60 s, deterministic)

| Policy | Change | Success | Time | AoA>25 | Nz out | beta RMS | (du/du_max)^2 el | Reversals el | Energy lost |
|---|---|---|---|---|---|---|---|---|---|
| v1/49 | baseline, 3e8 | 90.4% | 10.2 s | 15.9% | 3.60% | 5.35 | 0.83 | 25.1 | 2205 ft |
| scratch/49 | + envelope penalties | 87.0% | 9.5 s | 6.3% | 0.00% | 2.82 | 0.85 | 25.1 | 2043 ft |
| ar10/49 | + decide every 0.2 s | 99.3% | 9.4 s | 5.6% | 0.04% | 2.67 | 0.90 | 3.2 | 1571 ft |
| lp/49 | + command low-pass 0.3 | 100.0% | 7.8 s | 6.8% | 0.00% | 2.06 | 0.30 | 0.1 | 1342 ft |

All four used the same seed (0) and the same simulated flight time (3e8 sim steps). Each row changes one thing from the row above.
