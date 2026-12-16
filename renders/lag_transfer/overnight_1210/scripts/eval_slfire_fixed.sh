#!/bin/bash
# 2026-12-10 14:45 (WORKLOG 23): start_slfire.sh waited on the run dir "*_BVR_${exp}_F16_ppo_${exp}", but the run
# directory is named after the scenario (bvr_league), so it never found a checkpoint and did no eval. Same eval loop,
# glob fixed to "*_BVR_*_ppo_${exp}". Never overwrites a result.
cd "$(dirname "$0")/.."
NP=$(cd ../../.. && pwd)
PY=/home/jaeho/anaconda3/envs/Neuralplane/bin/python
export PATH=/home/jaeho/anaconda3/envs/Neuralplane/bin:$PATH
run() {
  out=logs/eval_$1_${2//\//-}.log
  [ -s "$out" ] && return
  $PY scripts/eval_attack.py $1 $2 --fights 1000 --seed 11 2>&1 | grep -v "CDdHT\|owner of\|NVML\|raw_cnt" > "$out"
  echo "$(date +%H:%M) done $out"
}
exp=bvr_league_slfire

for ep in 5 10 15 20 25 30 35 40 45 49; do
  d=$(ls -d $NP/scripts/runs/2026-12-10_*_BVR_*_ppo_${exp} | tail -1)
  until [ -f $d/episode_$ep/actor_latest.pt ] || ! pgrep -f "experiment-name ${exp} " >/dev/null; do sleep 60; d=$(ls -d $NP/scripts/runs/2026-12-10_*_BVR_*_ppo_${exp} | tail -1); done
  [ -f $d/episode_$ep/actor_latest.pt ] || break
  sleep 20
  run bvr_attack_bt $exp/$ep
  run bvr_attack_robust $exp/$ep
  if [ $((ep % 10)) = 0 ] || [ $ep = 49 ]; then
    out=results/crossplay/league_slfire_ep${ep}
    [ -s $out.txt ] || { $PY scripts/crossplay.py --pilots $exp/$ep bvr_attack_bt/49 bvr_attack_bt/25 bvr_dodge_robust/19 bvr_selfplay_robust/99 bt rule \
        --per-pair 200 --out $out > logs/crossplay_league_slfire_ep${ep}.log 2>&1; echo "$(date +%H:%M) done $out"; }
  fi
done
echo "$(date +%H:%M) all slfire checkpoints evaluated"
