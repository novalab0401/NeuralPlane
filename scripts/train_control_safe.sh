#!/bin/sh
env="Control"
scenario="control_realistic_safe"
model='F16'
algo="ppo"
exp="safe_v1"
seed=0
device="cuda:0"

# Experiment 1 of the envelope study: same task as control_realistic, plus reward penalties for
# AoA > 25 deg, load factor outside +9/-3 g, sideslip, and control-surface chatter
# (envs/reward_functions/envelope_reward.py, magnitudes in envs/configs/control_realistic_safe.yaml).
# Continues from the realistic_v1_cont final policy so only the new penalties change its behavior.
# --model-dir loads actor/critic weights only; the critic still predicts the old reward at first.
# The logged average_episode_rewards includes the penalties, so it is lower than realistic_v1's
# and not comparable: compare runs with renders/safe_v1/scripts/eval_envelope.py instead.
# Everything else matches train_control_realistic.sh (2000 rollout threads, ~4 h for 3e8 steps).

echo "env is ${env}, scenario is ${scenario}, model is ${model}, algo is ${algo}, exp is ${exp}, seed is ${seed}"
python train/train_F16sim.py \
    --env-name ${env} --algorithm-name ${algo} --scenario-name ${scenario} --model-name ${model} --experiment-name ${exp} \
    --model-dir runs/2026-11-13_19-50-43_Control_control_realistic_F16_ppo_realistic_v1_cont/episode_49 \
    --seed ${seed} --device ${device} --n-training-threads 1 --n-rollout-threads 2000 --cuda \
    --log-interval 1 --save-interval 10 \
    --num-mini-batch 50 --buffer-size 3000 --num-env-steps 3e8 \
    --lr 3e-4 --gamma 0.99 --ppo-epoch 16 --clip-params 0.2 --max-grad-norm 2 --entropy-coef 1e-3 \
    --hidden-size "128 128" --act-hidden-size "128 128" --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 8
