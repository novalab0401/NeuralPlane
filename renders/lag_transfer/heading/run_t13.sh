#!/bin/bash
# T1-3 after training: waits for the lag_heading training to end, takes its newest actor_latest.pt, runs it unchanged
# in LAG (8 processes x 25 envs), in LAG with the wind perturbation (the floor), and in NeuralPlane on the GPU
# (200 envs in one batch), 1000 decisions each (one 200 s episode per env), then the analysis and the speed benchmarks.
# Results: renders/lag_transfer/heading/results/t13/ ; log: renders/lag_transfer/heading/results/t13/run.log
set -u
PY=/home/jaeho/anaconda3/envs/Neuralplane/bin/python
NP=/home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane
LAG=/home/jaeho/jaeho_ws/f16_combat/src/LAG
H=$NP/renders/lag_transfer/heading
OUT=$H/results/t13
RUN=$NP/scripts/runs/2026-12-09_17-37-55_LAGHeading_lag_heading_F16_ppo_lag_heading
F="CDdHT\|owner of\|NVML\|raw_cnt\|Warning\|JSBSim\|^$\|startup\|JSBSim-ML"
mkdir -p $OUT
while pgrep -f "train_F16sim.py --env-name LAGHeading" >/dev/null; do sleep 30; done
ACTOR=$(ls -t $RUN/episode_*/actor_latest.pt | head -1)
echo "$(date) training ended; actor: $ACTOR"
cp -n "$ACTOR" $OUT/actor_used.pt                       # a copy of the exact weights evaluated (never overwritten)
SEED=1000; K=8; PER=25; STEPS=1000
cd $LAG
for k in $(seq 0 $((K - 1))); do
  s=$((SEED + k * PER))
  $PY $H/lag_side.py mode=policy actor=$OUT/actor_used.pt seed=$s n=$PER steps=$STEPS out=$OUT/lag_$k.npz 2>&1 | grep -v "$F" > $OUT/lag_$k.log &
  $PY $H/lag_side.py mode=policy actor=$OUT/actor_used.pt seed=$s n=$PER steps=$STEPS perturb=1e-9 out=$OUT/floor_$k.npz 2>&1 | grep -v "$F" > $OUT/floor_$k.log &
done
cd $NP
/usr/bin/time -f "np_side gpu: %e s" $PY $H/np_side.py mode=policy actor=$OUT/actor_used.pt seed=$SEED n=$((K * PER)) steps=$STEPS device=cuda out=$OUT/np_gpu.npz 2>&1 | grep -v "NVML\|raw_cnt"
wait
echo "$(date) runs done"
L=$(for k in $(seq 0 $((K - 1))); do printf "$OUT/lag_$k.npz,"; done | sed 's/,$//')
FL=$(for k in $(seq 0 $((K - 1))); do printf "$OUT/floor_$k.npz,"; done | sed 's/,$//')
$PY $H/t13_analyze.py lag=$L np=$OUT/np_gpu.npz floor=$FL out=$OUT/t13 2>&1 | grep -v "RuntimeWarning\|nanmax\|nanmedian"
echo "$(date) speed: NeuralPlane env only on the GPU"
$PY $H/bench_np.py device=cuda sizes=1,64,512,4000,16000,32000 decisions=150 2>&1 | grep -v "NVML\|raw_cnt" | tee $OUT/bench_np.txt
echo "$(date) speed: LAG env only, 1 / 8 / 23 processes at once"
cd $LAG
for P in 1 8 23; do
  for j in $(seq 1 $P); do $PY $H/bench_lag.py decisions=3000 2>&1 | grep "decisions/s" > $OUT/bench_lag_p${P}_$j.txt & done
  wait
  echo "LAG $P processes: $(cat $OUT/bench_lag_p${P}_*.txt | awk '{s += $(NF-6)} END {printf "%.0f", s}') decisions/s in total" | tee -a $OUT/bench_lag.txt
done
echo "$(date) all done"
