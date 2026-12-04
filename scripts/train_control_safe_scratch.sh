#!/bin/sh
env="Control"
scenario="control_realistic_safe"
model='F16'
algo="ppo"
exp="safe_scratch"
seed=0
device="cuda:0"

# Controlled version of Experiment 1 (envelope penalties), trained from scratch.
# safe_v1 continued from realistic_v1_cont, so it had 3e8 more training steps than the policy it was
# compared against, and the penalty effect was mixed with the effect of extra training.
# This run matches train_control_realistic.sh (realistic_v1) in everything except the reward:
# same random initial weights (seed 0), same 3e8 steps, same hyperparameters, no --model-dir.
# Compare safe_scratch/<ep> with v1/<ep> using renders/safe_v1/scripts/eval_envelope.py.
# The logged average_episode_rewards includes the penalties, so it is not comparable with realistic_v1's.

echo "env is ${env}, scenario is ${scenario}, model is ${model}, algo is ${algo}, exp is ${exp}, seed is ${seed}"
python train/train_F16sim.py \
    --env-name ${env} --algorithm-name ${algo} --scenario-name ${scenario} --model-name ${model} --experiment-name ${exp} \
    --seed ${seed} --device ${device} --n-training-threads 1 --n-rollout-threads 2000 --cuda \
    --log-interval 1 --save-interval 10 \
    --num-mini-batch 50 --buffer-size 3000 --num-env-steps 3e8 \
    --lr 3e-4 --gamma 0.99 --ppo-epoch 16 --clip-params 0.2 --max-grad-norm 2 --entropy-coef 1e-3 \
    --hidden-size "128 128" --act-hidden-size "128 128" --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 8
