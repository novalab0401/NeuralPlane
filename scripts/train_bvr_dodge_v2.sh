#!/bin/sh
env="BVR"
scenario="bvr_dodge_v2"
model='F16'
algo="ppo"
exp="bvr_dodge_v2"
seed=0
device="cuda:0"

# Stage 2, missile evasion: red (the policy) has no missiles; blue flies at it by rule and launches two.
# Reward: +50 for each missile that misses, -200 for being hit or leaving the flight limits.
# One "env step" here is one 1 s decision in one fight. 4000 fights x 150 decisions per update;
# 3e7 env steps = 50 updates, a checkpoint every 10.
# The log prints how the fights of each update ended (envs/bvr_env.py pop_stats), and TensorBoard gets the same under bvr/.
# gamma 0.995 looks about 200 s ahead (a long shot flies for over a minute); entropy 1e-2 keeps the four discrete
# choices from collapsing early. Network and the rest follow the control runs.

# Decision-consistency BVR dodge (renders/lag_transfer/robust/REPORT.md): envs/configs/bvr_dodge_v2.yaml = bvr_dodge with
# the robust flight-controller settings, observation noise 0.02, the last choice observed and -0.2 per changed choice.
# From scratch (the observation has 36 entries now), entropy 3e-3 (was 1e-2) so the final choices are decisive.
echo "env is ${env}, scenario is ${scenario}, model is ${model}, algo is ${algo}, exp is ${exp}, seed is ${seed}"
systemd-inhibit --what=idle:sleep:handle-lid-switch --why="NeuralPlane RL training" \
python train/train_F16sim.py \
    --env-name ${env} --algorithm-name ${algo} --scenario-name ${scenario} --model-name ${model} --experiment-name ${exp} \
    --seed ${seed} --device ${device} --n-training-threads 1 --n-rollout-threads 4000 --cuda \
    --log-interval 1 --save-interval 10 \
    --num-mini-batch 20 --buffer-size 150 --num-env-steps 3e7 \
    --lr 3e-4 --gamma 0.995 --ppo-epoch 4 --clip-params 0.2 --max-grad-norm 2 --entropy-coef 3e-3 \
    --hidden-size "128 128" --act-hidden-size "128 128" --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 8
