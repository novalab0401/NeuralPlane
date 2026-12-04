#!/bin/sh
env="Control"
scenario="control_realistic_safe_ar10"
model='F16'
algo="ppo"
exp="safe_ar10"
seed=0
device="cuda:0"

# Experiment 2: safe_scratch plus action repeat 10 (the policy decides every 0.2 s, like LAG).
# Same reward, task, seed and hyperparameters as train_control_safe_scratch.sh. Matched in simulated time:
#   num-env-steps counts decisions here, so 3e7 decisions x 10 = 3e8 simulation steps (same as safe_scratch),
#   buffer-size 300 decisions = 60 s of flight per rollout thread per update (safe_scratch: 3000 x 0.02 s),
#   which keeps 50 updates.
# gamma 0.99 per decision now spans ~20 s of flight instead of ~2 s.
# Compare with safe_scratch using renders/safe_v1/scripts/eval_envelope.py (it holds actions the same way).

echo "env is ${env}, scenario is ${scenario}, model is ${model}, algo is ${algo}, exp is ${exp}, seed is ${seed}"
python train/train_F16sim.py \
    --env-name ${env} --algorithm-name ${algo} --scenario-name ${scenario} --model-name ${model} --experiment-name ${exp} \
    --seed ${seed} --device ${device} --n-training-threads 1 --n-rollout-threads 2000 --cuda \
    --log-interval 1 --save-interval 10 \
    --num-mini-batch 50 --buffer-size 300 --num-env-steps 3e7 \
    --lr 3e-4 --gamma 0.99 --ppo-epoch 16 --clip-params 0.2 --max-grad-norm 2 --entropy-coef 1e-3 \
    --hidden-size "128 128" --act-hidden-size "128 128" --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 8
