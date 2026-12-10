#!/bin/bash
# Overnight 2026-12-10: evaluate each checkpoint of the two attack trainings as it appears (eval_attack.py, 1000 fights,
# seed 11, deterministic, no observation noise) -> logs/eval_<config>_<exp>-<ep>.log. Never overwrites a log.
cd "$(dirname "$0")/.."
PY=/home/jaeho/anaconda3/envs/Neuralplane/bin/python
RUNS=../../../scripts/runs
run() {  # config pilot
  out=logs/eval_$1_${2//\//-}.log
  [ -s "$out" ] && return
  $PY scripts/eval_attack.py $1 $2 --fights 1000 --seed 11 2>&1 | grep -v "CDdHT\|owner of\|NVML\|raw_cnt" > "$out"
  echo "$(date +%H:%M) done $out"
}
# baselines on the radar config
run bvr_attack_radar_robust rule
run bvr_attack_radar_robust bvr_dodge_robust/19
for ep in 5 10 15 20 25 30 35 40 45 49; do
  for exp in bvr_attack_robust bvr_attack_radar_robust; do
    d=$(ls -d $RUNS/2026-12-10_*_BVR_${exp}_F16_ppo_${exp} | tail -1)
    until [ -f $d/episode_$ep/actor_latest.pt ] || ! pgrep -f "experiment-name ${exp} " >/dev/null; do sleep 60; done
    [ -f $d/episode_$ep/actor_latest.pt ] && sleep 20 && run $exp $exp/$ep
  done
done
