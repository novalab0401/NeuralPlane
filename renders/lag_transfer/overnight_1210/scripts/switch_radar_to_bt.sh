#!/bin/bash
# Overnight 2026-12-10 (WORKLOG section 14): bvr_attack_radar_robust already kills 1.000 of the rule at ep25, so once
# its ep30 checkpoint is written, stop it (checkpoints kept) and continue from ep30 against the behaviour tree
# (scripts/train_bvr_attack_radar_bt.sh). Then evaluate every new checkpoint against the tree and against the rule.
cd "$(dirname "$0")/.."
OV=$(pwd)
NP=../../..
PY=/home/jaeho/anaconda3/envs/Neuralplane/bin/python
RUN=$(cd $NP && pwd)/scripts/runs/$(ls $NP/scripts/runs | grep _BVR_bvr_attack_radar_robust_F16_ppo_bvr_attack_radar_robust | tail -1) # was: $(ls -d $NP/scripts/runs/2026-12-10_*_BVR_bvr_attack_radar_robust_F16_ppo_bvr_attack_radar_robust | tail -1)
until [ -f $RUN/episode_30/actor_latest.pt ]; do sleep 30; done
sleep 60                                     # let the save finish
PID=$(pgrep -f "python train/train_F16sim.py .*--experiment-name bvr_attack_radar_robust ")
echo "$(date +%H:%M) ep30 saved; stopping radar training PID $PID"
[ -n "$PID" ] && kill $PID
sleep 30
cd $NP/scripts; export PATH=/home/jaeho/anaconda3/envs/Neuralplane/bin:$PATH  # (fixed after the 07:24 run: nohup had no conda python)
MODEL_DIR=$(cd $RUN/episode_30 && pwd) nohup ./train_bvr_attack_radar_bt.sh > $OV/logs/train_bvr_attack_radar_bt.log 2>&1 &
echo "$(date +%H:%M) started radar-vs-BT training from $RUN/episode_30"
cd $OV
run() {
  out=logs/eval_$1_${2//\//-}.log
  [ -s "$out" ] && return
  $PY scripts/eval_attack.py $1 $2 --fights 1000 --seed 11 2>&1 | grep -v "CDdHT\|owner of\|NVML\|raw_cnt" > "$out"
  echo "$(date +%H:%M) done $out"
}
run bvr_attack_radar_bt bvr_attack_radar_robust/30   # starting point against the tree
run bvr_attack_radar_robust bvr_attack_radar_robust/30
exp=bvr_attack_radar_bt
sleep 120
for ep in 5 10 15 20 25 30 35 40 45 49; do
  d=$(ls -d $NP/scripts/runs/2026-12-10_*_BVR_${exp}_F16_ppo_${exp} | tail -1)
  until [ -f $d/episode_$ep/actor_latest.pt ] || ! pgrep -f "experiment-name ${exp} " >/dev/null; do sleep 60; d=$(ls -d $NP/scripts/runs/2026-12-10_*_BVR_${exp}_F16_ppo_${exp} | tail -1); done
  [ -f $d/episode_$ep/actor_latest.pt ] || break
  sleep 20
  run bvr_attack_radar_bt $exp/$ep
  run bvr_attack_radar_robust $exp/$ep
done
