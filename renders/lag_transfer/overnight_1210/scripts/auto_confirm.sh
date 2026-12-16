#!/bin/bash
# 2026-12-11 (WORKLOG section 25): every checkpoint line that says PASS in results/criteria_<exp>[_t<t>].txt gets the
# new-fights re-judgement (confirm_pass.sh, seed 23, double fights). Only a pass that survives it counts as success.
cd "$(dirname "$0")/.."
while true; do
  for f in results/criteria_bvr_r*.txt; do
    case $f in *seed23*) continue;; esac
    grep "PASS" $f 2>/dev/null | while read line; do
      s=${line%%:*}; spec=${s%_t*}; t=0.5; [ "$s" != "$spec" ] && t=${s##*_t}
      exp=${spec%/*}; ep=${spec#*/}
      [ -s results/criteria_${exp}_t${t}_seed23.txt ] && grep -q "^$spec" results/criteria_${exp}_t${t}_seed23.txt && continue
      echo "$(date +%H:%M) confirming $spec t=$t" >> logs/auto_confirm.log
      scripts/confirm_pass.sh $spec $t >> logs/auto_confirm.log 2>&1
    done
  done
  sleep 300
done
