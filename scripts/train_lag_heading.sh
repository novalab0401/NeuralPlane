#!/bin/sh
env="LAGHeading"
scenario="lag_heading"
model='F16'
algo="ppo"
exp="lag_heading"
seed=0
device="cuda:0"
# Track T1 of renders/lag_transfer/EXPERIMENT_PLAN.md: LAG's HeadingTask (envs/lag_heading_env.py, envs/configs/lag_heading.yaml:
# LAG's observation, action, starts, targets, terminations and reward, unchanged) on the GPU port of LAG's F-16. The
# trained actor is then run unchanged in LAG's own SingleControlEnv (renders/lag_transfer/heading/lag_side.py).
# Network as LAG's heading run (scripts/train_heading.sh in LAG): 128 128 / 128 128 / GRU 128, gamma 0.99, entropy 1e-3,
# lr 3e-4. Batch: 4000 envs x 150 decisions (30 s) per update instead of LAG's 32 x 3000; 1e8 env steps as LAG.
echo "env is ${env}, scenario is ${scenario}, model is ${model}, algo is ${algo}, exp is ${exp}, seed is ${seed}"
systemd-inhibit --what=idle:sleep:handle-lid-switch --why="NeuralPlane RL training" \
${PYTHON:-python} train/train_F16sim.py \
    --env-name ${env} --algorithm-name ${algo} --scenario-name ${scenario} --model-name ${model} --experiment-name ${exp} \
    --seed ${seed} --device ${device} --n-training-threads 1 --n-rollout-threads 4000 --cuda \
    --log-interval 1 --save-interval 10 \
    --num-mini-batch 20 --buffer-size 150 --num-env-steps 1e8 \
    --lr 3e-4 --gamma 0.99 --ppo-epoch 4 --clip-params 0.2 --max-grad-norm 2 --entropy-coef 1e-3 \
    --hidden-size "128 128" --act-hidden-size "128 128" --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 8
