# Track T1: LAG HeadingTask on the GPU (worklog)

Goal (see `../EXPERIMENT_PLAN.md`, section 7): replicate LAG's HeadingTask in NeuralPlane on the GPU port
`envs/models/lag_f16.py`, confirm against LAG's own code (`src/LAG`, `SingleControlEnv('1/heading')`) that it is the
same environment, train in NeuralPlane, then run the trained actor unchanged in LAG and compare the behaviour.
This one-off cross-check uses LAG's code. Later scenarios are written once in NeuralPlane and only compared on the
JSBSim backend.

## Files

| file | role |
|---|---|
| `envs/lag_heading_env.py`, `envs/configs/lag_heading.yaml` | LAG's HeadingTask: obs 12, MultiDiscrete [41,41,41,30], 0.2 s decisions, starts, targets, terminations, reward |
| `scripts/train/train_F16sim.py` | `--env-name LAGHeading` registered (train + eval) |
| `scripts/train_lag_heading.sh` | training: 4000 envs x 150 decisions, LAG's network and gamma/entropy/lr, 1e8 steps |
| `common.py` | state keys, open-loop action sequences (random walk on the action indices, with holds) |
| `lag_side.py` | LAG's `SingleControlEnv` (unchanged LAG code, `wandb` stubbed), openloop or LAG `PPOActor` |
| `np_side.py` | `LAGHeadingEnv` with the same seeds; `perturb=eps` adds an artificial rounding difference |
| `compare.py` | per-decision obs / reward / state difference, episode ends |

## Log

1. **Smoke test (4 envs x 300 decisions).** Obs entry 11 (vc) differed by 1e-2: the port's calibrated airspeed was
   the subsonic formula only. Replaced it with JSBSim's `VcalibratedFromMach` (Rayleigh pitot for M >= 1 and the
   AFFTC 4.17 iteration). After that: position 1.6e-8 ft, angle 1.4e-11 deg, obs <= 4.5e-12, reward <= 5.9e-8, same
   episode ends and targets. An earlier obs diff of 0.6 was a recording mistake in `np_side.py` (it read the obs after
   the target change); fixed by recording `env.obs64`.
2. **Training smoke test** (256 envs, 3 updates, GPU shared with another run): runs, about 1000 FPS, the stats line
   (unreached heading / extreme state / overload / low altitude / timeout / episode length / targets reached) prints.
3. **Open loop, 32 envs x 1500 decisions (300 s), seed 100, LAG vs NeuralPlane CPU**
   (`results/compare_openloop_s100_lag_vs_cpu.txt`):
   - All 32 envs end their episodes at the same decisions (7 to 11 episodes each), with the same new targets.
   - 47,722 of 47,740 compared decisions: position <= 1.6e-8 ft, obs <= 1.1e-11.
   - 18 decisions in 3 envs (12, 20, 25) differ more, up to 0.65 ft / 0.07 deg / obs 1.3e-3. All three are the same
     situation: diving at about 35 deg, Mach ~1.55, 8,350 ft, in the last 0.6 to 2 s before the LowAltitude end
     (2,500 m = 8,202 ft). The difference grows from 1e-9 by about 10x per decision, which is how a rounding
     difference grows where the dynamics are very sensitive, not how a model difference shows up (a jump).
   - Next: the same model against itself (CPU vs CUDA, and CPU vs CPU with a 1e-12 perturbation) to check whether
     the same spots grow by themselves.
4. **Same model against itself** (`results/compare_openloop_s100_{lag_vs_cuda,cpu_vs_cuda,cpu_vs_perturb}.txt`):

   | pair | same episode ends | envs above 1e-4 ft | largest position | largest angle |
   |---|---|---|---|---|
   | LAG vs NeuralPlane CPU | 32/32 | 12, 20, 25 | 0.65 ft | 0.07 deg |
   | LAG vs NeuralPlane CUDA | 32/32 | 12, 20 | 1.92 ft | 0.23 deg |
   | NeuralPlane CPU vs CUDA (identical code) | 32/32 | 12, 20, 25 | 1.27 ft | 0.16 deg |
   | NeuralPlane CPU vs CPU with a 1e-12 perturbation each decision | 32/32 | 12, 20, 25 | 2.19 ft | 2.3 deg |

   The same three spots grow by themselves, at the same or a larger size, when the model is compared with itself.
   The LAG-vs-NeuralPlane difference there is therefore the sensitivity of that flight condition (supersonic dive just
   above the LowAltitude floor) amplifying rounding, not a modelling difference. Everywhere else LAG and NeuralPlane
   agree to rounding level (1e-8 ft, 1e-11 obs) for 300 s.
   **Conclusion of the open-loop check: NeuralPlane's LAGHeadingEnv is LAG's HeadingTask (same model, same task),
   on the CPU and on the GPU.**
5. **E1 (`robust/scripts/parity_wide.py`)**: added `fbw=0|1` (fbw-override; LAG's tasks fly with 0) and fixed an
   import bug (parity_lag_f16 parsed the script's arguments). Smoke test 4 aircraft x 10 s: 1e-8 ft both ways. Full
   run 64 aircraft x 300 s, fbw 1 and 0, launched (`robust/results/plan/E1/`, logs `robust/logs/E1_parity_wide_*`).
6. **Training launched** (`scripts/train_lag_heading.sh`, log `scripts/train_lag_heading.log`). The script now calls
   `${PYTHON:-python}` (the first launch from a shell without the conda env failed: no torch). 4000 envs, about
   8,900 FPS while sharing the GPU, so 1e8 steps in about 3 h. Update 0: 95% of episodes end at LowAltitude, as an
   untrained policy should.
7. **E1 re-run after the empty-set fix, 256 aircraft x 60 s, seed 1** (`robust/results/plan/E1/parity_wide_256x60s_seed1_fbw{0,1}.txt`):
   through the FCS (fbw 0) worst position 1.45e-8 ft at 1 s, 3.64e-8 ft at 60 s (one blip 1.6e-5 ft at 40 s);
   surfaces direct (fbw 1) worst 0.0064 ft at 60 s, 90th percentile 5e-7 ft; CPU vs CUDA of the same code 0.0016 ft
   (the same order: sensitivity of extreme attitudes, AoA to 180 deg). 182 of 256 aircraft left the range (below
   1,000 ft) by 60 s on the FCS path. The 64 x 300 s `.pt` data are kept; their text report still has to be re-made.
8. **LAG speed** (`bench_lag.py`): 1,600 decisions/s in one CPU process (random actions, env only). The machine has
   24 cores, so the fair comparison needs LAG in parallel processes and lag_f16 env-only on the GPU (after training).
9. **LAG-side perturbation for the LAG-vs-LAG floor**: `lag_side.py perturb=<fps>` sets the wind (N, E, D) to
   +-<fps> after every decision (JSBSim's velocity properties are read-only; the wind is writable). 1e-9 ft/s is about
   1e-12 of the airspeed. Backup of the script before the change: scratchpad `lag_side_before_perturb.py`.
10. **T1-3 smoke, checkpoint episode_60 (mid-training), 4 envs x 500 decisions, seed 500** (`results/t13_smoke/`):
    LAG vs NeuralPlane CPU: same actions at all 500 decisions, position 6.6e-5 ft at decision 500, obs 5e-8.
    LAG vs LAG with perturb=1e-9: same actions, position 0.0071 ft. The NeuralPlane difference is 100x below the floor.
    Speed: LAG side 2,000 decisions in about 9 s (actor included); np_side on CPU 58 s (batch 4, slow on CPU).
11. **T1-3 full run queued** (`run_t13.sh`, log `results/t13/run.log`): waits for the training to end, copies the
    newest `actor_latest.pt` to `results/t13/actor_used.pt`, runs it in LAG (8 processes x 25 envs, seeds 1000-1199),
    in LAG with perturb=1e-9 (floor) and in NeuralPlane on the GPU (200 envs), 1000 decisions each, then
    `t13_analyze.py` (branching, trajectories, episode statistics with bootstrap CIs) and the speed benchmarks
    (`bench_np.py` on the GPU; `bench_lag.py` in 1 / 8 / 23 processes at once).
12. **T1-3 full run, done** (`results/t13/t13.txt`, `t13_rows.json`; policy `results/t13/actor_used.pt` = last
    checkpoint of the training, episode_165). 200 envs x 1000 decisions (200 s), seeds 1000-1199.
    | pair | envs with identical actions for 1000 decisions | same episode ends | largest gap in non-branched envs |
    |---|---|---|---|
    | LAG vs NeuralPlane GPU | **157 / 200** | 199 / 200 | **1.01 ft** |
    | LAG vs LAG, perturb=1e-9 ft/s (floor) | 117 / 200 | 198 / 200 | 6.5 ft |
    First differing decision: NeuralPlane 564-988, floor 380-995 (NeuralPlane branches later and less often than LAG
    against itself). Episode statistics (return 469.1, length 987.9, timeout 0.93, targets reached 5.925, mean action
    indices, action changes) agree to the third digit; every NP-LAG 95% bootstrap CI contains 0 and is as wide as the
    floor's. Paired first episodes: same length 199/200, same targets reached 200/200.
    **Conclusion: demonstration (2) passes. The NeuralPlane-trained policy flies in LAG as in NeuralPlane, within
    LAG's own run-to-run floor.**
13. **Speed** (`results/t13/bench_np.txt`, `bench_lag.txt`; random actions, env only, resets included; CPU Intel Core
    Ultra 9 290HX, 24 cores):
    | | decisions/s |
    |---|---|
    | LAG 1 / 8 / 23 processes | 1,743 / 7,782 / 20,541 |
    | lag_f16 GPU n=1 / 64 / 512 | 7 / 446 / 3,261 |
    | lag_f16 GPU n=4,000 (training size) | 24,327 |
    | lag_f16 GPU n=16,000 / 32,000 | 82,631 / 123,299 |
    One batched decision costs 134 ms at n=1 and 164 ms at n=4,000: the port is bound by kernel-launch overhead, not by
    the number of aircraft. At the training size it is only about as fast as LAG on all 24 cores; at 32,000 aircraft it
    is about 6x faster. Next for speed: CUDA Graph / torch.compile / fused ops, then re-run the open-loop check.
14. **Report**: Claude Doc "JSBSim F-16을 GPU로 옮기기" written with all sections, charts and the four figures
    (policy_in_lag_trained_lag.png, match_before_after.png, cont49 fight 28 before/after).
15. **Closing figure** `plot_t13_overlay.py` -> `results/t13/t13_overlay.png`, `t13_overlay.txt` (from the saved T1-3
    data, nothing re-flown). Ground tracks of 12 never-branched flights plus heading / altitude / speed / bank of env 52,
    with LAG drawn thick orange and NeuralPlane dashed blue on top. Env 52: 55.7 km and 6 target changes in 200 s,
    largest gap 1.1e-8 ft; the 12 tracks: 1.5e-2 ft. Added to the report with a summary box at the top and
    everyday-scale translations (1e-8 ft = 3 nm; 1.01 ft = 31 cm; 0.0064 ft = 2 mm).
16. **Attempt 1 shown as a flight, not as fight outcomes** (`../scripts/attempt1_before_after.py`, outputs
    `../attempt1_before_after.{txt,png,npz}`, side check `../attempt1_port_float64.txt`). compare_flight's 'hard'
    script (120 s limit manoeuvres), same F16FlightControl on both aircraft, three starts:
    | | before matching | attempt 1 (f100 + aero_gear_up + lef) | attempt 2 (lag_f16, CPU) |
    |---|---|---|---|
    | mean speed gap (600/700/800 ft/s) | 40 / 19 / 79 ft/s | 4 / 14 / 40 ft/s | 0 / 0 / 0 |
    | altitude gap at 120 s | -1409 / +299 / +4929 ft | +391 / +322 / +887 ft | 0 / -1 / -1 ft |
    | position gap at 120 s | 0.55 / 0.42 / (8.65) km | 0.25 / 0.38 / (7.89) km | 0.6 / 6.9 / 13.7 m |
    The 800 ft/s km values are a turn-direction split at the 180 deg reversal (LAG left, NeuralPlane right; headings
    17 deg apart at 80 s), not the model. lag_f16's metres are the controller's float32 g measurement; with
    measure_float64 on both sides it is <= 1.2 mm over 120 s. The script reuses compare_flight.fly() unchanged and
    does not touch compare_flight*.txt/png; `replot` redraws from the npz (fixed: it read sys.argv after overwriting it).
    Report: attempt 1 section now shows this figure and table instead of the 40-fight outcome table; the controller
    and command-path matching (REPORT.md 2.2, 2.6) added. Speed section reworded to "the flights matched while
    computed on the GPU at scale"; the LAG-process comparison chart was taken out of the report (numbers stay in
    item 13).
