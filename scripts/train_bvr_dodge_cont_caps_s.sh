#!/bin/sh
env="BVR"
scenario="bvr_dodge_cont"
model='F16'
algo="ppo"
exp="bvr_dodge_cont_caps_s"
seed=0
device="cuda:0"
model_dir="runs/2026-12-08_13-36-47_BVR_bvr_dodge_cont_F16_ppo_bvr_dodge_cont/episode_49"

# Fine-tune of bvr_dodge_cont/49 with CAPS smoothness regularization in the PPO update (Mysore et al., ICRA 2021;
# algorithms/ppo/ppo_trainer.py caps_losses). Same env, config and rewards as bvr_dodge_cont: the loss acts on the
# policy's output only, not on the reward. Why (renders/lag_transfer/robust/WORKLOG.md, step 13): bvr_dodge_cont/49
# moves its command so much with small observation differences that two runs of the same simulator drift km apart.
# spatial only: |mu(s) - mu(s + N(0, 0.02))|^2, coefficient 1.0 (the policy should not move its command on observation differences below the training noise)
echo "env is ${env}, scenario is ${scenario}, model is ${model}, algo is ${algo}, exp is ${exp}, seed is ${seed}, from ${model_dir}"
systemd-inhibit --what=idle:sleep:handle-lid-switch --why="NeuralPlane RL training" \
python train/train_F16sim.py \
    --env-name ${env} --algorithm-name ${algo} --scenario-name ${scenario} --model-name ${model} --experiment-name ${exp} \
    --seed ${seed} --device ${device} --n-training-threads 1 --n-rollout-threads 4000 --cuda \
    --log-interval 1 --save-interval 5 --model-dir ${model_dir} \
    --num-mini-batch 20 --buffer-size 150 --num-env-steps 1.2e7 \
    --lr 1e-4 --gamma 0.995 --ppo-epoch 4 --clip-params 0.2 --max-grad-norm 2 --entropy-coef 1e-3 \
    --caps-spatial-coef 1.0 --caps-sigma 0.02 \
    --hidden-size "128 128" --act-hidden-size "128 128" --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 8
