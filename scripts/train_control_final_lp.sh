#!/bin/sh
env="Control"
scenario="control_realistic_safe_ar10_lp"
model='F16'
algo="ppo"
exp="final_lp"
seed=0
device="cuda:0"

# Final long run: the safe_ar10_lp setup (envelope penalties, 0.2 s decisions, command low-pass 0.3), scaled up.
# Not an ablation: env, reward and PPO settings are unchanged; only the parallel aircraft and the budget grow.
#   12000 rollout threads (benchmark 2026-11-17, 1 update each: 2000 -> 7.3k, 4000 -> 11.9k, 8000 -> 15.0k,
#   16000 -> 17.7k decisions/s; peak RAM 8.7 GB at 8000, 15.4 GB at 16000; 12000 keeps ~12 GB with headroom)
#   6e8 decisions = 6e9 sim steps, 20x safe_ar10_lp (~10 h overnight); 3.6M decisions (60 s of flight per thread)
#   per update, ~166 updates; a checkpoint every 10 updates, so the best one can be picked afterwards
# systemd-inhibit keeps the laptop from suspending (idle, sleep, lid) while training runs.
# Evaluate checkpoints with renders/safe_v1/scripts/eval_envelope.py final/<episode>.

echo "env is ${env}, scenario is ${scenario}, model is ${model}, algo is ${algo}, exp is ${exp}, seed is ${seed}"
systemd-inhibit --what=idle:sleep:handle-lid-switch --why="NeuralPlane RL training" \
python train/train_F16sim.py \
    --env-name ${env} --algorithm-name ${algo} --scenario-name ${scenario} --model-name ${model} --experiment-name ${exp} \
    --seed ${seed} --device ${device} --n-training-threads 1 --n-rollout-threads 12000 --cuda \
    --log-interval 1 --save-interval 10 \
    --num-mini-batch 50 --buffer-size 300 --num-env-steps 6e8 \
    --lr 3e-4 --gamma 0.99 --ppo-epoch 16 --clip-params 0.2 --max-grad-norm 2 --entropy-coef 1e-3 \
    --hidden-size "128 128" --act-hidden-size "128 128" --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 8
