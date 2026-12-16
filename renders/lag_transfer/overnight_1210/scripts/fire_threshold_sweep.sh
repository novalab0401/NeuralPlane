#!/bin/bash
# 2026-12-11 (WORKLOG section 25): is the SL run's loss against the tree (0.904 vs 0.987) the fire head being too
# cautious? Evaluate vs the tree (1000 fights, seed 11) with the launch threshold moved (NP_FIRE_THRESHOLD, act.py).
# t=0.5 must reproduce logs/eval_bvr_attack_bt_bvr_league_slfire-49.log exactly (check that the switch changes nothing).
cd "$(dirname "$0")/.."
PY=/home/jaeho/anaconda3/envs/Neuralplane/bin/python
export PATH=/home/jaeho/anaconda3/envs/Neuralplane/bin:$PATH
for job in "bvr_league_slfire/49 0.5" "bvr_league_slfire/49 0.3" "bvr_league_slfire/49 0.2" "bvr_league_slfire/49 0.4" "bvr_league_slfire/49 0.1" "bvr_league/49 0.3"; do
  set -- $job; out=logs/thr_eval_bvr_attack_bt_${1//\//-}_t$2.log
  [ -s $out ] && continue
  NP_FIRE_THRESHOLD=$2 $PY scripts/eval_attack.py bvr_attack_bt $1 --fights 1000 --seed 11 2>&1 | grep -v "CDdHT\|owner of\|NVML\|raw_cnt" > $out
  echo "$(date +%H:%M) $1 t=$2: $(grep -m1 'all ' $out | cut -c1-230)"
done
