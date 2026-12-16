#!/bin/bash
# 2026-12-11 (WORKLOG section 25): whenever round_eval.sh has judged a checkpoint of <exp> at the default threshold,
# judge it again at fire threshold <t> (round_eval_thr.sh). usage: auto_thr.sh <t> <exp>...
cd "$(dirname "$0")/.."
t=$1; shift
while true; do
  left=0
  for exp in "$@"; do
    for ep in 10 20 30 40 49; do
      [ -s results/criteria_${exp}_t$t.txt ] && grep -q "^$exp/$ep" results/criteria_${exp}_t$t.txt && continue
      left=1
      grep -q "^$exp/$ep:" results/criteria_${exp}.txt 2>/dev/null || continue
      scripts/round_eval_thr.sh $exp/$ep $t >> logs/auto_thr.log 2>&1
      echo "$(date +%H:%M) done $exp/$ep t=$t" >> logs/auto_thr.log
    done
  done
  [ $left = 0 ] && break
  pgrep -f "round_eval.sh" >/dev/null || [ $left = 1 ] || break
  sleep 120
done
