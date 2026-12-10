#!/bin/sh
env="BVR"
scenario="bvr_attack_radar_robust"
model='F16'
algo="ppo"
exp="bvr_attack_radar_robust"
seed=0
device="cuda:0"
# Overnight 2026-12-10 (renders/lag_transfer/overnight_1210/WORKLOG.md): attack and survive, with radar and seeker limits. Red (policy, 4 missiles)
# against a scripted blue (2 missiles, shoots back; evades in half the fights). Starts from bvr_dodge_robust/19 (read
# only): same observation and action spaces, already evades; its launch head was never rewarded.
# 16000 fights in parallel (env throughput 2.6x of 4000, overnight_1210/logs/bench_bvr_env.log); 150 decisions per
# rollout = 2.4M samples per update, 40 minibatches. 1.2e8 env steps = 50 updates, a checkpoint every 5.
model_dir="runs/2026-12-08_11-08-36_BVR_bvr_dodge_robust_F16_ppo_bvr_dodge_robust/episode_19"

echo "env is ${env}, scenario is ${scenario}, model is ${model}, algo is ${algo}, exp is ${exp}, seed is ${seed}, from ${model_dir}"
systemd-inhibit --what=idle:sleep:handle-lid-switch --why="NeuralPlane RL training" \
python train/train_F16sim.py \
    --env-name ${env} --algorithm-name ${algo} --scenario-name ${scenario} --model-name ${model} --experiment-name ${exp} \
    --seed ${seed} --device ${device} --n-training-threads 1 --n-rollout-threads 16000 --cuda \
    --log-interval 1 --save-interval 5 --model-dir ${model_dir} \
    --num-mini-batch 40 --buffer-size 150 --num-env-steps 1.2e8 \
    --lr 3e-4 --gamma 0.995 --ppo-epoch 4 --clip-params 0.2 --max-grad-norm 2 --entropy-coef 3e-3 \
    --hidden-size "128 128" --act-hidden-size "128 128" --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 8
