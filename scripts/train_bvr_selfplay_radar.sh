#!/bin/sh
env="BVR"
scenario="bvr_selfplay_radar"
model='F16'
algo="ppo"
exp="bvr_selfplay_radar"
seed=0
device="cuda:0"

# Stage 4, the full fight with radar and seeker limits: launching and guiding a missile need the target inside the
# launcher's radar cone until the missile's own seeker takes over, and a missile is only noticed once that seeker is on.
# Reward as in train_bvr_selfplay.sh.
# One "env step" here is one 1 s decision in one fight. 4000 fights x 150 decisions per update;
# 6e7 env steps = 100 updates, a checkpoint every 10.
# The log prints how the fights of each update ended (envs/bvr_env.py pop_stats), and TensorBoard gets the same under bvr/.
# gamma 0.995 looks about 200 s ahead (a long shot flies for over a minute); entropy 1e-2 keeps the four discrete
# choices from collapsing early. Network and the rest follow the control runs.

echo "env is ${env}, scenario is ${scenario}, model is ${model}, algo is ${algo}, exp is ${exp}, seed is ${seed}"
systemd-inhibit --what=idle:sleep:handle-lid-switch --why="NeuralPlane RL training" \
python train/train_F16sim.py \
    --env-name ${env} --algorithm-name ${algo} --scenario-name ${scenario} --model-name ${model} --experiment-name ${exp} \
    --seed ${seed} --device ${device} --n-training-threads 1 --n-rollout-threads 4000 --cuda \
    --log-interval 1 --save-interval 10 \
    --num-mini-batch 20 --buffer-size 150 --num-env-steps 6e7 \
    --lr 3e-4 --gamma 0.995 --ppo-epoch 4 --clip-params 0.2 --max-grad-norm 2 --entropy-coef 1e-2 \
    --hidden-size "128 128" --act-hidden-size "128 128" --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 8
