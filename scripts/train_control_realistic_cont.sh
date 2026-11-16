#!/bin/sh
env="Control"
scenario="control_realistic"
model='F16'
algo="ppo"
exp="realistic_v1_cont"
seed=0
device="cuda:0"

# NOTE: original values were --n-rollout-threads 3000 --num-mini-batch 5, which OOM'd
# on a 16GB laptop GPU (RTX 5080 Laptop). train_control.sh uses 300 threads / 50 mini-batches.
# Realistic F16 actuator limits, reachable pitch targets, and speeds/altitudes kept inside the
# model's valid envelope (envs/configs/control_realistic.yaml).
# Continues realistic_v1 from its final checkpoint (episode_49, 3e8 steps): reward and success were still rising.
# --model-dir loads actor/critic weights only; Adam state restarts and the step counter starts again from 0.
# 2000 rollout threads: a rollout step costs ~the same for 300 or 3000 aircraft on the GPU, so more threads
# cut wall time (~6.5h -> ~2.3h). Update-time CPU RAM peaks at ~2.5x the buffer (~19 GB total at 2000).

echo "env is ${env}, scenario is ${scenario}, model is ${model}, algo is ${algo}, exp is ${exp}, seed is ${seed}"
python train/train_F16sim.py \
    --env-name ${env} --algorithm-name ${algo} --scenario-name ${scenario} --model-name ${model} --experiment-name ${exp} \
    --model-dir runs/2026-11-13_14-56-13_Control_control_realistic_F16_ppo_realistic_v1/episode_49 \
    --seed ${seed} --device ${device} --n-training-threads 1 --n-rollout-threads 2000 --cuda \
    --log-interval 1 --save-interval 10 \
    --num-mini-batch 50 --buffer-size 3000 --num-env-steps 3e8 \
    --lr 3e-4 --gamma 0.99 --ppo-epoch 16 --clip-params 0.2 --max-grad-norm 2 --entropy-coef 1e-3 \
    --hidden-size "128 128" --act-hidden-size "128 128" --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 8