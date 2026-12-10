#!/bin/sh
env="BVR"
scenario="bvr_dodge_cont"
model='F16'
algo="ppo"
exp="bvr_dodge_cont"
seed=0
device="cuda:0"

# Stage 2, missile evasion: red (the policy) has no missiles; blue flies at it by rule and launches two.
# Reward: +50 for each missile that misses, -200 for being hit or leaving the flight limits.
# One "env step" here is one 1 s decision in one fight. 4000 fights x 150 decisions per update;
# 3e7 env steps = 50 updates, a checkpoint every 10.
# The log prints how the fights of each update ended (envs/bvr_env.py pop_stats), and TensorBoard gets the same under bvr/.
# gamma 0.995 looks about 200 s ahead (a long shot flies for over a minute); entropy 1e-2 keeps the four discrete
# choices from collapsing early. Network and the rest follow the control runs.

# Continuous-command BVR dodge (renders/lag_transfer/robust/REPORT.md): envs/configs/bvr_dodge_cont.yaml = bvr_dodge's
# task and rewards, the robust flight-controller settings, observation noise 0.02, and action_mode: continuous (a
# Gaussian policy; its mean is the deterministic command). Entropy 1e-3: for a Gaussian it only keeps the exploration
# noise from collapsing; it does not flatten the deterministic command the way it flattens option probabilities.
echo "env is ${env}, scenario is ${scenario}, model is ${model}, algo is ${algo}, exp is ${exp}, seed is ${seed}"
systemd-inhibit --what=idle:sleep:handle-lid-switch --why="NeuralPlane RL training" \
python train/train_F16sim.py \
    --env-name ${env} --algorithm-name ${algo} --scenario-name ${scenario} --model-name ${model} --experiment-name ${exp} \
    --seed ${seed} --device ${device} --n-training-threads 1 --n-rollout-threads 4000 --cuda \
    --log-interval 1 --save-interval 10 \
    --num-mini-batch 20 --buffer-size 150 --num-env-steps 3e7 \
    --lr 3e-4 --gamma 0.995 --ppo-epoch 4 --clip-params 0.2 --max-grad-norm 2 --entropy-coef 1e-3 \
    --hidden-size "128 128" --act-hidden-size "128 128" --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 8
