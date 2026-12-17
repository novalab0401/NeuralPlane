#!/bin/sh
# 2v2 MAPPO smoke / speed run (2026-12-17, dev_2v2; WORK_PLAN week 2 steps 3 and D of the plan discussion).
# Exp 2 condition (bvr_team.yaml: radar tracks, lossless link) against the 2-ship behaviour tree. A few updates only,
# to read FPS and check that the whole loop (rollout, MAPPO update, eval, save) runs on the GPU at scale.
#   cd scripts && N=4000 UPDATES=3 sh train_bvr_team_smoke.sh      (from scripts/, as the 1v1 training scripts)
#   cd scripts && N=1000 UPDATES=2 EVAL_N=512 sh train_bvr_team_smoke.sh   (also runs the eval env)
#   cd scripts && N=4000 UPDATES=40 SAVE=5 EXP=bvr_team_exp2_trial sh train_bvr_team_smoke.sh   (step D trial: checkpoints every 5 updates, judged with eval_team.py)
env="BVRTeam"
scenario="bvr_team"
model='F16'
algo="mappo"
N="${N:-4000}"                 # fights in parallel (4 aircraft each, 2 of them learning)
BUF="${BUF:-160}"              # decisions per rollout (a multiple of the chunk length 8)
UPDATES="${UPDATES:-3}"
exp="${EXP:-bvr_team_smoke_n${N}}"
seed="${SEED:-0}"
device="cuda:0"
steps=$((N * BUF * UPDATES))
overrides='{"scripted_pilot": "bt"}'
EVAL_N="${EVAL_N:-0}"          # >0: evaluate after every update with EVAL_N parallel fights until EVAL_N fights end
eval_args=""
[ "${EVAL_N}" -gt 0 ] && eval_args="--use-eval --eval-interval 1 --n-eval-rollout-threads ${EVAL_N} --eval-episodes ${EVAL_N}"

echo "env ${env}, scenario ${scenario}, algo ${algo}, exp ${exp}, seed ${seed}, ${N} fights x ${BUF} decisions x ${UPDATES} updates"
python train/train_F16sim.py \
    --env-name ${env} --algorithm-name ${algo} --scenario-name ${scenario} --model-name ${model} --experiment-name ${exp} \
    --env-overrides "${overrides}" \
    --seed ${seed} --device ${device} --n-training-threads 1 --n-rollout-threads ${N} --cuda \
    --log-interval 1 --save-interval ${SAVE:-1000} ${eval_args} \
    --num-mini-batch 40 --buffer-size ${BUF} --num-env-steps ${steps} \
    --lr 3e-4 --gamma 0.995 --ppo-epoch 4 --clip-params 0.2 --max-grad-norm 2 --entropy-coef 3e-3 \
    --hidden-size "128 128" --act-hidden-size "128 128" --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 8
