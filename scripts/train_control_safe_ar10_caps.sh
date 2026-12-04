#!/bin/sh
env="Control"
scenario="control_realistic_safe_ar10"
model='F16'
algo="ppo"
exp="safe_ar10_caps"
seed=0
device="cuda:0"

# Experiment 3: safe_ar10 plus CAPS smoothness regularization in the PPO update
# (Mysore et al., ICRA 2021; algorithms/ppo/ppo_trainer.py caps_losses). Env, reward, seed and all other
# settings are identical to train_control_safe_ar10.sh, so any difference comes from the training loss.
# Weights 0.03: in a one-update test from the safe_ar10 policy, 0.03 pulled on the actor with ~25% of the
# PPO gradient while keeping the PPO ratio at ~1.0; 0.1 pushed the ratio to 0.90 (overriding PPO), 0.01 gave ~10%.
# sigma 0.05: observation perturbation for the spatial term (obs are mostly radians, sin/cos and rad/s).
# Compare with safe_ar10 using renders/safe_v1/scripts/eval_envelope.py ar10/49 caps/49.

echo "env is ${env}, scenario is ${scenario}, model is ${model}, algo is ${algo}, exp is ${exp}, seed is ${seed}"
python train/train_F16sim.py \
    --env-name ${env} --algorithm-name ${algo} --scenario-name ${scenario} --model-name ${model} --experiment-name ${exp} \
    --seed ${seed} --device ${device} --n-training-threads 1 --n-rollout-threads 2000 --cuda \
    --log-interval 1 --save-interval 10 \
    --num-mini-batch 50 --buffer-size 300 --num-env-steps 3e7 \
    --lr 3e-4 --gamma 0.99 --ppo-epoch 16 --clip-params 0.2 --max-grad-norm 2 --entropy-coef 1e-3 \
    --caps-temporal-coef 0.03 --caps-spatial-coef 0.03 --caps-sigma 0.05 \
    --hidden-size "128 128" --act-hidden-size "128 128" --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 8
