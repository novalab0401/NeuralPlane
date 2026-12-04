# safe_ar10: predictions made before training (2026-11-17)

Experiment 2 is safe_scratch with action repeat 10: the policy decides every 0.2 s instead of every 0.02 s.
It is matched to safe_scratch in reward, seed, simulated flight time (3e8 sim steps) and number of updates (50).
These predictions were written by Claude before training started; the user asked for them.

| Metric | safe_scratch/49 | Prediction | Confidence | Reasoning |
|---|---|---|---|---|
| Reversals/s (el/ail/rud) | 25.1 / 22.1 / 27.6 | ~2-4 each | high | Commands change at most 5 times/s, so the surface can change direction at most ~5 times/s |
| (du/du_max)^2 | 0.85 / 0.75 / 0.74 | 0.3-0.6 | low | If the policy keeps commanding large swings, the surface still moves at full rate for most of each 0.2 s hold. Fewer reversals does not mean slow movement |
| AoA > 25 deg time | 6.3% | 5-10% | medium | Same penalty; the longer horizon helps anticipation, the coarser timing makes fine limiting harder |
| Nz outside +9/-3 g | 0.00% | ~0% | medium | Large penalty; a 0.2 s hold could overshoot briefly |
| beta RMS | 2.82 deg | 2.5-3.5 deg | low | Fine rudder coordination gets coarser |
| Energy lost per episode | 2043 ft | 1500-1800 ft | medium | gamma 0.99 now spans ~20 s, so the cost of refilling energy becomes visible at decision time |
| Success | 87.0% | 85-92% | low | Longer horizon (+) versus coarser control (-) |
| Time to success | 9.5 s | 9-10 s | low | Same trade-off |

Also changed, and a possible confound: each update now trains on 600k decisions instead of 6M,
although they cover the same flight time. Fewer samples per update could slow learning.
Credit assignment over 10x fewer decisions could speed it up.

## Results (2026-11-17; eval_envelope.py scratch/49 ar10/49, same eval conditions; raw: eval_scratch49_vs_ar10_49.txt)

Training wall time: safe_scratch 4.13 h, safe_ar10 1.15 h. Final training reward (same definition for both): -16.5 vs +87.9.

| Metric | safe_scratch/49 | safe_ar10/49 | Prediction | Hit? |
|---|---|---|---|---|
| Success | 87.0% | 99.3% | 85-92% | no (better) |
| Time to success | 9.5 s | 9.4 s | 9-10 s | yes |
| AoA > 25 deg time, max | 6.3%, 35.2 | 5.6%, 33.9 | 5-10% | yes |
| Nz outside +9/-3 g time, range | 0.00%, -3.1~9.7 | 0.04%, -7.8~10.5 | ~0%, brief overshoot | roughly (rare but larger excursions) |
| beta RMS, abs>5 deg | 2.82, 8.2% | 2.67, 6.4% | 2.5-3.5 | yes |
| (du/du_max)^2 el/ail/rud | 0.85/0.75/0.74 | 0.90/0.77/0.75 | 0.3-0.6 | no (did not drop) |
| Reversals/s el/ail/rud | 25.1/22.1/27.6 | 3.2/2.2/2.3 | 2-4 | yes |
| Energy lost/episode | 2043 ft | 1571 ft | 1500-1800 | yes |
| Episodes in 3000 steps | 3012 | 5489 | | |
