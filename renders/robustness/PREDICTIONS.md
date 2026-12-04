# Robustness sweep of final/100: setup and predictions before the run (2026-11-18)

No training. final/100 flies the usual evaluation (control_realistic, seed 42, 1000 envs x 60 s, deterministic,
0.2 s decisions, command low-pass 0.3). One perturbation at a time, at increasing strength.
- Script: `scripts/robust_sweep.py`.
- Model hooks: `envs/models/F16/F16_dynamics.py` (`xcg`, `mass_scale`, `aero_scale`). Their defaults reproduce the nominal model.
- Check: with no perturbation the sweep reproduces eval_envelope final/100 exactly (8557 episodes, 100%, 6.5 s, AoA>25 11.7%).

| Perturbation | Levels | Real-world meaning |
|---|---|---|
| Sensor noise | 0, 1, 2, 5, 10 x base | base: attitude/AoA/beta 0.5 deg, rates 0.5 deg/s, airspeed 5 ft/s, altitude 20 ft |
| Sensor delay | 0, 20, 60, 100, 200 ms | data-bus, filter and processing lag |
| Command delay | 0, 20, 60, 100, 200 ms | computer-to-actuator lag |
| Center of gravity | 0.30, 0.32, 0.34, 0.36, 0.38 chord | fuel and stores; the neutral point is 0.35, so aft of it the airframe is unstable |
| Mass and inertia | 0.8, 0.9, 1.0, 1.1, 1.2 x | fuel and stores load |
| Aero coefficient error | +-0, 5, 10, 20, 30 % (random per env) | a different F-16 model, e.g. JSBSim in LAG |

## Predictions (Claude)

| Perturbation | Prediction | Confidence |
|---|---|---|
| Sensor noise | >= 99% success up to 5x, >= 95% at 10x. The 0.2 s decisions and the low-pass filter average the noise out. | medium |
| Sensor delay | >= 99% up to 60 ms. Overshoot (AoA, beta) grows at 100 ms. 85-95% at 200 ms. | medium |
| Command delay | Almost the same curve as sensor delay: both are the same total lag in the loop. | medium |
| Center of gravity | Fine to 0.34. Worse at 0.36 (just unstable). Collapses at 0.38 (< 50%). | high (see note) |
| Mass and inertia | >= 98% everywhere. Heavier means slower and more AoA, because the same lift needs more AoA. | medium |
| Aero error | >= 98% up to 10%, >= 95% at 30%. | low |

First to break, within realistic ranges: center of gravity moving aft.
- An unstable airframe needs fast corrections.
- This policy only corrects every 0.2 s, and it smooths those corrections too.
- Note: a 50-env, 6 s smoke test at CG 0.38 already gave 21% success, so the confidence for that row comes partly from that test.

## User's prediction

"안깨져야지~": nothing breaks; the policy holds up under all six perturbations.

## Results (2026-11-18, 28 min; `sweep_final_100.txt`, `sweep_final_100.png`)

| Perturbation | Success by level | Prediction held? |
|---|---|---|
| Sensor noise 0/1/2/5/10x | 100 / 100 / 100 / 99.9 / 99.6% (time 6.5 -> 7.8 s) | yes |
| Sensor delay 0/20/60/100/200 ms | 100 / 100 / 100 / 99.9 / 90.8% (200 ms: AoA max 46, beta RMS 6.2) | yes |
| Command delay 0/20/60/100/200 ms | 100 / 100 / 100 / 99.9 / 89.8% (same curve as sensor delay) | yes |
| CG 0.30/0.32/0.34/0.36/0.38 | 100 / 100 / 99.9 / 85.2 / 65.4% | mostly. AoA>25 already doubles at 0.32 (11.7 -> 21.4%) and max AoA hits 45 deg at 0.34. 0.38 was 65%, not < 50%. |
| Mass 0.8/0.9/1.0/1.1/1.2x | 89.1 / 97.9 / 100 / 100 / 100% | **no**: the lighter airframe fails |
| Aero error +-0/5/10/20/30% | 100 / 100 / 100 / 99.7 / 99.0% | yes |

User ("nothing breaks"): right for noise, aero error and delay up to 100 ms.

Failure causes (`scripts/fail_cause.py`; sim-step hits of each termination, which may overlap):
- Mass 0.8: Overload only (1130). The same pull on less mass gives more g (a = L/m).
  - The policy has learned how much elevator gives how much turn for the nominal mass. It does not regulate g itself.
  - Note: model mass is 636.94 slug, about 20,500 lb. That is close to the F-16's empty weight (about 19,000 lb), so 0.8-0.9x is lighter than any real F-16.
  - Real loads only go heavier (up to about 2x at max takeoff weight), and the sweep stopped at 1.2x.
- CG 0.36: ExtremeState (932; AoA > 45 or |beta| > 30). This is a pitch departure of the unstable airframe.
- Command delay 200 ms: Overload 268, ExtremeState 113, UnreachPosture 65. These are overshoots.

Reading:
- Strong: sensor noise, delay up to 100 ms, and aero coefficient error up to +-30%. The last is the closest stand-in for a different simulator such as JSBSim.
- Weak, both in what the real F-16 FCS handles:
  - Stabilizing an aft CG.
  - Commanding g independently of mass (the F-16 pitch channel is a g command).
