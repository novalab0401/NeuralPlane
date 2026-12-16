#!/bin/bash
# 2026-12-10 (WORKLOG section 20): radar+BT already kills 0.998 of the tree (ep15); once its ep20 is saved, stop it
# (checkpoints kept) and give its share of the GPU to the league + supervised-fire run (scripts/train_bvr_league_slfire.sh),
# which starts from the same checkpoint as the league run (bvr_attack_bt ep49). Then evaluate its checkpoints exactly as
# the league's: tree + rule (eval_attack.py, 1000 fights) every 5, cross-play vs trained policies every 10.
cd "$(dirname "$0")/.."
OV=$(pwd)
NP=$(cd ../../.. && pwd)
PY=/home/jaeho/anaconda3/envs/Neuralplane/bin/python
export PATH=/home/jaeho/anaconda3/envs/Neuralplane/bin:$PATH
RB=$(ls -d $NP/scripts/runs/2026-12-10_*_BVR_bvr_attack_radar_bt_F16_ppo_bvr_attack_radar_bt | tail -1)
until [ -f $RB/episode_20/actor_latest.pt ]; do sleep 30; done
sleep 60
PID=$(pgrep -f "python train/train_F16sim.py .*--experiment-name bvr_attack_radar_bt ")
echo "$(date +%H:%M) radar_bt ep20 saved; stopping PID $PID"
[ -n "$PID" ] && kill $PID
BT=$(ls -d $NP/scripts/runs/2026-12-10_*_BVR_bvr_attack_bt_F16_ppo_bvr_attack_bt | tail -1)
until [ -f $BT/episode_49/actor_latest.pt ]; do sleep 60; done
sleep 30
cd $NP/scripts
MODEL_DIR=$BT/episode_49 setsid nohup ./train_bvr_league_slfire.sh > $OV/logs/train_bvr_league_slfire.log 2>&1 < /dev/null &
echo "$(date +%H:%M) started league+slfire training from $BT/episode_49"
cd $OV
run() {
  out=logs/eval_$1_${2//\//-}.log
  [ -s "$out" ] && return
  $PY scripts/eval_attack.py $1 $2 --fights 1000 --seed 11 2>&1 | grep -v "CDdHT\|owner of\|NVML\|raw_cnt" > "$out"
  echo "$(date +%H:%M) done $out"
}
exp=bvr_league_slfire
sleep 300
for ep in 5 10 15 20 25 30 35 40 45 49; do
  d=$(ls -d $NP/scripts/runs/2026-12-10_*_BVR_${exp}_F16_ppo_${exp} | tail -1)
  until [ -f $d/episode_$ep/actor_latest.pt ] || ! pgrep -f "experiment-name ${exp} " >/dev/null; do sleep 60; d=$(ls -d $NP/scripts/runs/2026-12-10_*_BVR_${exp}_F16_ppo_${exp} | tail -1); done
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
