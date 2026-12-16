#!/bin/bash
# Record the three matchups used to study R4/40 (2026-12-16): its 77 % draws, mirror fights, and wins over the tree.
export PATH=/home/jaeho/anaconda3/envs/Neuralplane/bin:$PATH
cd "$(dirname "$0")/../.."
python renders/viewer/record_fights.py --red bvr_r4_slfire_bt7/40 --blue bvr_attack_bt/49 --fights 24
python renders/viewer/record_fights.py --red bvr_r4_slfire_bt7/40 --blue bvr_r4_slfire_bt7/40 --fights 24
python renders/viewer/record_fights.py --red bvr_r4_slfire_bt7/40 --blue bt --fights 12
