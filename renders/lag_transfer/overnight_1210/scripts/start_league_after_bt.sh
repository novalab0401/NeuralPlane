#!/bin/bash
# 2026-12-10 (WORKLOG section 17): when the tree training (bvr_attack_bt) has written episode_49 and exited, start
# the league training from it (scripts/train_bvr_league.sh), detached (setsid) so it outlives any Claude session.
# Then evaluate each league checkpoint against the tree (bvr_attack_bt) and the rule (bvr_attack_robust), 1000 fights,
# seed 11 -> logs/eval_<config>_bvr_league-<ep>.log (never overwrites).
cd "$(dirname "$0")/.."
OV=$(pwd)
NP=$(cd ../../.. && pwd)
PY=/home/jaeho/anaconda3/envs/Neuralplane/bin/python
export PATH=/home/jaeho/anaconda3/envs/Neuralplane/bin:$PATH
BT=$(ls -d $NP/scripts/runs/2026-12-10_*_BVR_bvr_attack_bt_F16_ppo_bvr_attack_bt | tail -1)
until [ -f $BT/episode_49/actor_latest.pt ] && ! pgrep -f "experiment-name bvr_attack_bt " >/dev/null; do sleep 60; done
sleep 30
cd $NP/scripts
MODEL_DIR=$BT/episode_49 setsid nohup ./train_bvr_league.sh > $OV/logs/train_bvr_league.log 2>&1 < /dev/null &
echo "$(date +%H:%M) started league training from $BT/episode_49"
cd $OV
run() {
  out=logs/eval_$1_${2//\//-}.log
  [ -s "$out" ] && return
  $PY scripts/eval_attack.py $1 $2 --fights 1000 --seed 11 2>&1 | grep -v "CDdHT\|owner of\|NVML\|raw_cnt" > "$out"
  echo "$(date +%H:%M) done $out"
}
run bvr_attack_bt bvr_attack_bt/49
run bvr_attack_robust bvr_attack_bt/49
exp=bvr_league
sleep 300
for ep in 5 10 15 20 25 30 35 40 45 49; do
  d=$(ls -d $NP/scripts/runs/2026-12-10_*_BVR_bvr_league_F16_ppo_${exp} | tail -1)
  until [ -f $d/episode_$ep/actor_latest.pt ] || ! pgrep -f "experiment-name ${exp} " >/dev/null; do sleep 60; d=$(ls -d $NP/scripts/runs/2026-12-10_*_BVR_bvr_league_F16_ppo_${exp} | tail -1); done
  [ -f $d/episode_$ep/actor_latest.pt ] || break
  sleep 20
  run bvr_attack_bt $exp/$ep
  run bvr_attack_robust $exp/$ep
done
echo "$(date +%H:%M) all league checkpoints evaluated"
