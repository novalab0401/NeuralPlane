# final_lp: long run of control_realistic_safe_ar10_lp (2026-11-18)

Same env as safe_ar10_lp, from scratch, seed 0. Changed: 12000 envs (vs lp's smaller batch), 6e8 decisions, 166 updates.
Evaluation: eval_envelope.py (control_realistic, seed 42, 1000 envs x 60 s, deterministic). Raw output: eval_checkpoints*.txt.

## Training reward
lp reached 133 at update 49. final_lp reached ~130 by update ~31, then 135-141 from update ~40 to ~120.
It dropped to 61 around update 121, then came back to 136 by update 165.

## Checkpoints
| Policy | Success | Time | AoA>25 (max) | Nz range | beta RMS | du^2 el/ail/rud | Energy lost |
|---|---|---|---|---|---|---|---|
| lp/49 | 100.0% | 7.8 s | 6.8% (31.4) | -3.3~9.0 | 2.06 | 0.30/0.22/0.20 | 1342 ft |
| final/20 | 97.1% | 8.5 s | 7.3% (29.9) | -1.0~9.0 | 1.31 | 0.14/0.06/0.06 | 1544 ft |
| final/40 | 100.0% | 7.2 s | 9.1% (30.5) | -2.5~8.6 | 1.53 | 0.25/0.15/0.17 | 1222 ft |
| final/60 | 100.0% | 6.7 s | 14.2% (29.8) | -3.6~9.9 | 1.61 | 0.19/0.13/0.15 | 1206 ft |
| final/80 | 100.0% | 6.6 s | 12.1% (30.7) | -3.3~10.0 | 1.68 | 0.18/0.12/0.13 | 1170 ft |
| final/100 | 100.0% | 6.5 s | 11.7% (31.0) | -2.9~10.0 | 1.72 | 0.16/0.12/0.11 | 1121 ft |
| final/120 | 97.4% | 6.7 s | 8.6% (45.5) | -7.3~10.4 | 2.62 | 0.18/0.12/0.12 | 1122 ft |
| final/165 | 99.7% | 6.6 s | 9.7% (37.2) | -4.9~9.9 | 1.94 | 0.16/0.11/0.11 | 1138 ft |

## Reading
- The reward stopped rising, but the flying kept changing. After update 40, time to success fell from 7.8 to 6.5 s, surface movement roughly halved, and less energy was lost.
- The cost was more time above 25 deg AoA (6.8% -> 12-14%) and Nz peaks of about 10 g. The reward pays for speed and penalizes this only mildly, so the two trade off and the sum stays flat.
- The update-121 collapse damaged the envelope: AoA reached 45 deg and Nz -7.3 g. By update 165 the policy had not fully recovered (AoA max 37 deg).
- Pick: final/100. It is the fastest and smoothest, and it loses the least energy, all before the collapse. final/40 is the choice if the envelope matters more than speed.
