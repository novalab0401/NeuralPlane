#!/bin/bash
# 2026-12-11 (WORKLOG section 25): evaluate one round run's checkpoints 10, 20, 30, 40, 49 as they appear: vs the tree
# (eval_attack.py, 1000 fights) and a cross-play against the judge pool, then check_criteria.py. Never overwrites a result.
# usage: round_eval.sh <exp>
cd "$(dirname "$0")/.."
NP=$(cd ../../.. && pwd)
PY=/home/jaeho/anaconda3/envs/Neuralplane/bin/python
export PATH=/home/jaeho/anaconda3/envs/Neuralplane/bin:$PATH
exp=$1
JUDGES="bvr_dodge_robust/19 bvr_attack_bt/49 bvr_league/49 bvr_league_slfire/49 bvr_selfplay_robust/99 bt rule"
for ep in 10 20 30 40 49; do
  until ls $NP/scripts/runs/*_BVR_*_ppo_${exp}/episode_$ep/actor_latest.pt >/dev/null 2>&1 || ! pgrep -f "experiment-name ${exp} " >/dev/null; do sleep 60; done
  ls $NP/scripts/runs/*_BVR_*_ppo_${exp}/episode_$ep/actor_latest.pt >/dev/null 2>&1 || break
  sleep 20
  out=logs/eval_bvr_attack_bt_${exp}-$ep.log
  [ -s $out ] || { $PY scripts/eval_attack.py bvr_attack_bt $exp/$ep --fights 1000 --seed 11 2>&1 | grep -v "CDdHT\|owner of\|NVML\|raw_cnt" > $out; }
  out=results/crossplay/round_${exp}_ep$ep
  [ -s $out.txt ] || $PY scripts/crossplay.py --pilots $exp/$ep $JUDGES --per-pair 200 --out $out > logs/crossplay_round_${exp}_ep$ep.log 2>&1
  $PY scripts/check_criteria.py $exp/$ep | tee -a results/criteria_${exp}.txt
  echo "$(date +%H:%M) done $exp/$ep"
done
echo "$(date +%H:%M) round_eval $exp finished"
