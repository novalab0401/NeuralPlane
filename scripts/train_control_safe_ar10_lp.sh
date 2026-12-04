#!/bin/sh
env="Control"
scenario="control_realistic_safe_ar10_lp"
model='F16'
algo="ppo"
exp="safe_ar10_lp"
seed=0
device="cuda:0"

# Experiment 3: safe_ar10 plus a command low-pass filter (command_lowpass 0.3 in control_realistic_safe_ar10_lp.yaml),
# trained with the filter in the loop so the policy can adapt to it. Reward, seed, decision rate and budget are
# identical to train_control_safe_ar10.sh, so differences come from the filter.
# Compare with safe_ar10 using renders/safe_v1/scripts/eval_envelope.py ar10/49 lp/49 (it applies the same filter).

echo "env is ${env}, scenario is ${scenario}, model is ${model}, algo is ${algo}, exp is ${exp}, seed is ${seed}"
python train/train_F16sim.py \
    --env-name ${env} --algorithm-name ${algo} --scenario-name ${scenario} --model-name ${model} --experiment-name ${exp} \
    --seed ${seed} --device ${device} --n-training-threads 1 --n-rollout-threads 2000 --cuda \
    --log-interval 1 --save-interval 10 \
    --num-mini-batch 50 --buffer-size 300 --num-env-steps 3e7 \
    --lr 3e-4 --gamma 0.99 --ppo-epoch 16 --clip-params 0.2 --max-grad-norm 2 --entropy-coef 1e-3 \
    --hidden-size "128 128" --act-hidden-size "128 128" --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 8
