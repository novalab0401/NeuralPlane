#!/bin/sh
env="BVR"
scenario="bvr_league4_bt7"
model='F16'
algo="ppo"
exp="bvr_r4_slfire_bt7"
seed=0
device="cuda:0"
# 2026-12-11 14:45 (WORKLOG section 25): ROUND 4, continues bvr_r3_slfire_run8/30 with config bvr_league4_bt7 (70% tree
# fights). One knob changed vs R3. (R3 header:) ROUND 3, continues bvr_r2_slfire_pbt5/30 (R2 keeps training as the control) with
# config bvr_league3_run8: 80% of tree pilots run home when out of missiles. One knob changed vs R2.
# (R2 header:) continues bvr_league2_slfire/20 (R1a)
# with config bvr_league2_pbt5: half the fights against the behaviour tree instead of 0.3. One knob changed.
# (was: 2026-12-10, WORKLOG section 20, branch dev_bvr_slfire): train_bvr_league.sh + SUPERVISED FIRE CONTROL (Han et al.,
# IEEE RA-L 2026): the launch head leaves PPO and learns P(hit) by BCE on (launch state, hit) pairs (--sl-fire).
# Everything else (config bvr_league, start checkpoint, PPO settings) is the same, for a side-by-side comparison.
# (section 17:) LEAGUE training. Blue in each fight is the
# behaviour tree or a frozen checkpoint (fixed members in envs/configs/bvr_league.yaml + this run's own checkpoints,
# added at every save), picked by PFSP (envs/bvr_league.py). Starts from the end of the tree training (bvr_attack_bt).
# Same scale and PPO settings as bvr_attack_bt: 16000 fights, 150 decisions per rollout, 50 updates, a checkpoint every 5.
model_dir="${MODEL_DIR:-$(ls -d runs/2026-12-11_*_BVR_bvr_league3_run8_F16_ppo_bvr_r3_slfire_run8 | tail -1)/episode_30}"

echo "env is ${env}, scenario is ${scenario}, model is ${model}, algo is ${algo}, exp is ${exp}, seed is ${seed}, from ${model_dir}"
systemd-inhibit --what=idle:sleep:handle-lid-switch --why="NeuralPlane RL training" \
python train/train_F16sim.py \
    --env-name ${env} --algorithm-name ${algo} --scenario-name ${scenario} --model-name ${model} --experiment-name ${exp} \
    --seed ${seed} --device ${device} --n-training-threads 1 --n-rollout-threads 16000 --cuda \
    --log-interval 1 --save-interval 5 --model-dir ${model_dir} \
    --num-mini-batch 40 --buffer-size 150 --num-env-steps 1.2e8 \
    --lr 3e-4 --gamma 0.995 --ppo-epoch 4 --clip-params 0.2 --max-grad-norm 2 --entropy-coef 3e-3 \
    --hidden-size "128 128" --act-hidden-size "128 128" --recurrent-hidden-size 128 --recurrent-hidden-layers 1 --data-chunk-length 8 \
    --sl-fire --sl-fire-coef 1.0 --sl-fire-batch 1024 --sl-fire-capacity 20000
