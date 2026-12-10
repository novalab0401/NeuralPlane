#!/bin/sh
env="BVR"
scenario="bvr_attack_radar_bt"
model='F16'
algo="ppo"
exp="bvr_attack_radar_bt"
seed=0
device="cuda:0"
# Overnight 2026-12-10 (renders/lag_transfer/overnight_1210/WORKLOG.md section 14): radar attack against the behaviour-tree
# opponent (envs/bvr_bt.py; a new blue pilot every fight: launch range, defence timing, notch or drag, crank, second
# shot, altitude, run when empty). Starts from bvr_attack_radar_robust's checkpoint (MODEL_DIR overrides; read only).
# Same scale as bvr_attack_radar_robust: 16000 fights, 150 decisions per rollout, 50 updates, a checkpoint every 5.
model_dir="${MODEL_DIR:-$(ls -d runs/2026-12-10_*_BVR_bvr_attack_radar_robust_F16_ppo_bvr_attack_radar_robust | tail -1)/episode_30}"

echo "env is ${env}, scenario is ${scenario}, model is ${model}, algo is ${algo}, exp is ${exp}, seed is ${seed}, from ${model_dir}"
systemd-inhibit --what=idle:sleep:handle-lid-switch --why="NeuralPlane RL training" \
python train/train_F16sim.py \
    --env-name ${env} --algorithm-name ${algo} --scenario-name ${scenario} --model-name ${model} --experiment-name ${exp} \
    --seed ${seed} --device ${device} --n-training-threads 1 --n-rollout-threads 16000 --cuda \
    --log-interval 1 --save-interval 5 --model-dir ${model_dir} \
    --num-mini-batch 40 --buffer-size 150 --num-env-steps 1.2e8 \
    --lr 3e-4 --gamma 0.995 --ppo-epoch 4 --clip-params 0.2 --max-grad-norm 2 --entropy-coef 3e-3 \
    --hidden-size "128 128" --act-hidden-size "128 128" --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 8
