#!/bin/bash
# Overnight 2026-12-10 (WORKLOG section 14): same as auto_eval_bt.sh for bvr_attack_radar_bt (radar + tree), against
# the tree (bvr_attack_radar_bt) and the rule (bvr_attack_radar_robust, to see it does not forget), 1000 fights, seed 11.
# -> logs/eval_<config>_bvr_attack_bt-<ep>.log; never overwrites.
cd "$(dirname "$0")/.."
PY=/home/jaeho/anaconda3/envs/Neuralplane/bin/python
RUNS=../../../scripts/runs
run() {
  out=logs/eval_$1_${2//\//-}.log
  [ -s "$out" ] && return
  $PY scripts/eval_attack.py $1 $2 --fights 1000 --seed 11 2>&1 | grep -v "CDdHT\|owner of\|NVML\|raw_cnt" > "$out"
  echo "$(date +%H:%M) done $out"
}
exp=bvr_attack_radar_bt
for ep in 5 10 15 20 25 30 35 40 45 49; do
  d=$(ls -d $RUNS/2026-12-10_*_BVR_${exp}_F16_ppo_${exp} | tail -1)
  until [ -f $d/episode_$ep/actor_latest.pt ] || ! pgrep -f "experiment-name ${exp} " >/dev/null; do sleep 60; d=$(ls -d $RUNS/2026-12-10_*_BVR_${exp}_F16_ppo_${exp} | tail -1); done
  [ -f $d/episode_$ep/actor_latest.pt ] || break
  sleep 20
  run bvr_attack_radar_bt $exp/$ep
  run bvr_attack_radar_robust $exp/$ep
done
