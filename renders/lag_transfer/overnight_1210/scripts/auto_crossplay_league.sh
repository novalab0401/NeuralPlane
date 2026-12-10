#!/bin/bash
# 2026-12-10 (WORKLOG section 18): the question for the league is whether red learns to kill a TRAINED evader, which
# eval_attack.py (tree / rule opponents) cannot show. For league checkpoints 10, 20, 30, 40, 49 run a small cross-play
# (scripts/crossplay.py, 4v4 missiles, 200 fights per ordered pair) against trained policies and the scripted pilots;
# after the last one, the full table with the league added. Never overwrites a result.
cd "$(dirname "$0")/.."
NP=$(cd ../../.. && pwd)
PY=/home/jaeho/anaconda3/envs/Neuralplane/bin/python
exp=bvr_league
until ls -d $NP/scripts/runs/2026-12-10_*_BVR_${exp}_F16_ppo_${exp} >/dev/null 2>&1; do sleep 60; done
for ep in 10 20 30 40 49; do
  d=$(ls -d $NP/scripts/runs/2026-12-10_*_BVR_${exp}_F16_ppo_${exp} | tail -1)
  until [ -f $d/episode_$ep/actor_latest.pt ] || ! pgrep -f "experiment-name ${exp} " >/dev/null; do sleep 60; done
  [ -f $d/episode_$ep/actor_latest.pt ] || break
  sleep 20
  out=results/crossplay/league_ep${ep}
  [ -s $out.txt ] && continue
  $PY scripts/crossplay.py --pilots $exp/$ep bvr_attack_bt/49 bvr_attack_bt/25 bvr_dodge_robust/19 bvr_selfplay_robust/99 bt rule \
      --per-pair 200 --out $out > logs/crossplay_league_ep${ep}.log 2>&1
  echo "$(date +%H:%M) done $out"
done
out=results/crossplay/crossplay_final_league
if [ ! -s $out.txt ] && [ -f $d/episode_49/actor_latest.pt ]; then
  $PY scripts/crossplay.py --pilots rule bt bvr_dodge_robust/19 bvr_selfplay_robust/99 bvr_attack_robust/15 bvr_attack_bt/25 bvr_attack_bt/49 \
      $exp/10 $exp/20 $exp/30 $exp/40 $exp/49 --per-pair 200 --out $out > logs/crossplay_final_league.log 2>&1
  echo "$(date +%H:%M) done $out"
fi
