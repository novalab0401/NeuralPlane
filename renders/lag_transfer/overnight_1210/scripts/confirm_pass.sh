#!/bin/bash
# 2026-12-11 (WORKLOG section 25): a checkpoint that passed check_criteria.py was picked as the best of many (checkpoints x
# thresholds), so its pass may be luck. Judge it again on NEW fights: other seed (23), twice the fights (tree 2000,
# cross-play 400 per ordered pair). usage: confirm_pass.sh <exp>/<ep> <t>
cd "$(dirname "$0")/.."
PY=/home/jaeho/anaconda3/envs/Neuralplane/bin/python
export PATH=/home/jaeho/anaconda3/envs/Neuralplane/bin:$PATH
spec=$1; t=$2; exp=${spec%/*}; ep=${spec#*/}; suf=_t${t}_seed23
JUDGES="bvr_dodge_robust/19 bvr_attack_bt/49 bvr_league/49 bvr_league_slfire/49 bvr_selfplay_robust/99 bt rule"
out=logs/eval_bvr_attack_bt_${exp}-$ep$suf.log
[ -s $out ] || { NP_FIRE_THRESHOLD=$t $PY scripts/eval_attack.py bvr_attack_bt $spec --fights 2000 --seed 23 2>&1 | grep -v "CDdHT\|owner of\|NVML\|raw_cnt" > $out; }
out=results/crossplay/round_${exp}_ep$ep$suf
[ -s $out.txt ] || $PY scripts/crossplay.py --pilots $spec $JUDGES --fire-threshold $spec=$t --per-pair 400 --seed 23 --out $out > logs/crossplay_round_${exp}_ep$ep$suf.log 2>&1
$PY scripts/check_criteria.py $spec $suf | tee -a results/criteria_${exp}$suf.txt
