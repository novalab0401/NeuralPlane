#!/bin/sh
env="BVR"
scenario="bvr_selfplay_robust"
model='F16'
algo="ppo"
exp="bvr_selfplay_robust"
seed=0
device="cuda:0"
# Stage 3 of the LAG transfer (renders/lag_transfer/robust/WORKLOG.md step 21): the full 1v1 fight against itself, on
# the lag_f16 port with all six parity fixes (2026-12-08) and the bvr_dodge_robust settings (float64 FCS measurement,
# observation noise 0.02). Starts from bvr_dodge_robust/19 (read only): same observation and action spaces; it already
# evades, and here it also learns to launch. Rewards are bvr_selfplay's (+200 hit, -200 lost, -10 per launch).
# lr 3e-4 and entropy 3e-3 (dodge fine-tunes used 1e-4 / 1e-3): the launch head was never rewarded in dodge.
# 6e7 env steps = 100 updates of 4000 fights x 150 decisions, a checkpoint every 10.
model_dir="runs/2026-12-08_11-08-36_BVR_bvr_dodge_robust_F16_ppo_bvr_dodge_robust/episode_19"

echo "env is ${env}, scenario is ${scenario}, model is ${model}, algo is ${algo}, exp is ${exp}, seed is ${seed}, from ${model_dir}"
systemd-inhibit --what=idle:sleep:handle-lid-switch --why="NeuralPlane RL training" \
python train/train_F16sim.py \
    --env-name ${env} --algorithm-name ${algo} --scenario-name ${scenario} --model-name ${model} --experiment-name ${exp} \
    --seed ${seed} --device ${device} --n-training-threads 1 --n-rollout-threads 4000 --cuda \
    --log-interval 1 --save-interval 10 --model-dir ${model_dir} \
    --num-mini-batch 20 --buffer-size 150 --num-env-steps 6e7 \
    --lr 3e-4 --gamma 0.995 --ppo-epoch 4 --clip-params 0.2 --max-grad-norm 2 --entropy-coef 3e-3 \
    --hidden-size "128 128" --act-hidden-size "128 128" --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 8
