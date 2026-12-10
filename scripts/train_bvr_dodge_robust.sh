#!/bin/sh
env="BVR"
scenario="bvr_dodge_robust"
model='F16'
algo="ppo"
exp="bvr_dodge_robust"
seed=0
device="cuda:0"
# Robustness fine-tune of bvr_dodge (renders/lag_transfer/robust/REPORT.md). Starts from the trained bvr_dodge
# policy (episode 49, read only) and trains on envs/configs/bvr_dodge_robust.yaml: the same task, the flight controller
# reading float64 state with a 0.05 s load-factor filter, and observation noise 0.02 in training.
# entropy-coef 1e-3 (was 1e-2): bvr_dodge/49 left 62% of its decisions within 0.05 probability of a tie, so its
# deterministic choices flip on differences of 0.001 in the observation (2% of decisions); a lower entropy bonus lets
# the choices settle. lr 1e-4 (was 3e-4) for fine-tuning. 1.2e7 env steps = 20 updates, a checkpoint every 5.
model_dir="runs/2026-12-07_17-40-43_BVR_bvr_dodge_F16_ppo_bvr_dodge/episode_49"

echo "env is ${env}, scenario is ${scenario}, model is ${model}, algo is ${algo}, exp is ${exp}, seed is ${seed}, from ${model_dir}"
systemd-inhibit --what=idle:sleep:handle-lid-switch --why="NeuralPlane RL training" \
python train/train_F16sim.py \
    --env-name ${env} --algorithm-name ${algo} --scenario-name ${scenario} --model-name ${model} --experiment-name ${exp} \
    --seed ${seed} --device ${device} --n-training-threads 1 --n-rollout-threads 4000 --cuda \
    --log-interval 1 --save-interval 5 --model-dir ${model_dir} \
    --num-mini-batch 20 --buffer-size 150 --num-env-steps 1.2e7 \
    --lr 1e-4 --gamma 0.995 --ppo-epoch 4 --clip-params 0.2 --max-grad-norm 2 --entropy-coef 1e-3 \
    --hidden-size "128 128" --act-hidden-size "128 128" --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 8
