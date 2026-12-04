# safe_v1: predictions made before evaluation (2026-11-16, during training at ~220M steps)

The user wrote these after seeing what changed (4 penalties added to the reward; everything else the same) and before any evaluation numbers.

| Metric | cont/49 baseline | Prediction | Reasoning given |
|---|---|---|---|
| Surface chatter ((du/du_max)^2, reversals/s) | 0.87 / 0.78 / 0.72, ~25 reversals/s | Drops a lot | - |
| Success rate | 97.3% | Drops slightly | Time to reach the target is limited, and the policy can no longer maneuver hard |
| Time to success | 9.9 s | Rises | Same as above |
| Energy height lost per episode | 1994 ft | Less | No more hard (high-AoA / high-g) maneuvers |

Not predicted: which penalty would drop least (AoA, G, sideslip).

## Results (eval_envelope.py cont/49 safe/49; same task, seed 42, 1000 envs x 3000 steps, deterministic)

Raw output: `eval_cont49_vs_safe49.txt`

| Metric | cont/49 | safe/49 | Prediction | Hit? |
|---|---|---|---|---|
| Success | 97.3% | 98.2% | drops slightly | no |
| Time to success | 9.9 s | 8.4 s | rises | no |
| AoA > 25 deg (time, max) | 19.7%, 45.0 | 10.9%, 38.0 | - | |
| Nz outside +9/-3 g (time, range) | 1.77%, -10.1~9.9 | 0.03%, -5.4~9.8 | - | |
| Sideslip (RMS, abs>5 deg time) | 5.45, 36.2% | 3.94, 18.0% | - | |
| (du/du_max)^2 el/ail/rud | 0.87/0.78/0.72 | 0.84/0.75/0.72 | drops a lot | no |
| Reversals/s el/ail/rud | 25.6/22.4/24.2 | 26.2/23.2/26.4 | drops a lot | no |
| Energy height lost/episode | 1994 ft | 1630 ft | less | yes |
| Episodes finished in 3000 steps | 4403 | 5368 | | |

Confound to keep in mind: safe/49 has 3e8 more training steps than cont/49 (9e8 vs 6e8 total), and cont's reward was still rising at its end.

## Training-length trend for the confound (eval_v1_49.txt, same eval conditions)

v1/49 (3e8 steps, old reward): success 90.4%, time 10.2 s, AoA>25 15.9% (max 45.0), Nz out 3.60% (-9.2~8.2 g),
beta RMS 5.35 (>5 deg 34.0%), (du/du_max)^2 0.83/0.69/0.67, reversals 25.1/22.4/23.7, energy lost 2205 ft.
v1 -> cont is "+3e8 steps, same reward"; cont -> safe is "+3e8 steps, + penalties".

## Controlled comparison: v1 vs safe_scratch (2026-11-17)

Both from the same random init (seed 0), same 3e8 steps and hyperparameters; only the reward differs.
Raw output: `eval_v1_49_vs_scratch49.txt`, `eval_v1_vs_scratch_checkpoints.txt`. Training reward at the end:
v1 +38, safe_scratch -16.5 (includes penalties; not comparable).

| Checkpoint | Success v1 / scratch | Time to success (s) | AoA>25 time % | Nz out % | beta RMS (deg) | Energy lost (ft) |
|---|---|---|---|---|---|---|
| 10 | 39.6 / 30.4 | 13.2 / 17.8 | 6.2 / 1.7 | 4.97 / 0.00 | 3.14 / 1.93 | 2583 / 3311 |
| 20 | 71.2 / 70.5 | 12.3 / 10.9 | 8.9 / 4.9 | 5.59 / 0.00 | 4.50 / 2.57 | 2452 / 2558 |
| 30 | 80.5 / 76.3 | 11.3 / 10.4 | 12.3 / 6.7 | 3.44 / 0.01 | 5.00 / 2.68 | 2390 / 2531 |
| 40 | 85.0 / 84.0 | 10.4 / 10.0 | 13.4 / 4.7 | 3.88 / 0.00 | 5.30 / 2.94 | 2203 / 2258 |
| 49 | 90.4 / 87.0 | 10.2 / 9.5 | 15.9 / 6.3 | 3.60 / 0.00 | 5.35 / 2.82 | 2205 / 2043 |

At 49: max AoA 45.0 / 35.2 deg, Nz range -9.2~8.2 / -3.1~9.7 g, |beta|>5 34.0% / 8.2%,
(du/du_max)^2 0.83/0.69/0.67 vs 0.85/0.75/0.74, reversals/s 25.1/22.4/23.7 vs 25.1/22.1/27.6.
