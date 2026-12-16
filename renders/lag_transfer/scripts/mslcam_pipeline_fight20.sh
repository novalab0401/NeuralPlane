#!/bin/bash
cd /home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane/renders/lag_transfer
export PATH=/home/jaeho/anaconda3/envs/Neuralplane/bin:$PATH
R=video3d/rec60_bvr_attack_bt_bvr_r4_slfire_bt7-40_lag_f16_seed3_n40.npz
G=video3d/rec60_bvr_attack_bt_bvr_r4_slfire_bt7-40_jsbsim_seed3_n40.npz
V=video3d/fight20_bvr_attack_bt_bvr_r4_slfire_bt7-40_lag_f16_seed3_n40_mslcam_vsLAG.mp4
python scripts/fight_video3d.py $R --ghost $G --missile-cam --fight 20 --workers 22 || exit 1
python scripts/fight_audio.py $R --fight 20 --video $V || exit 1
FF=$(python -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())")
$FF -loglevel error -n -i ${V%.mp4}_sound.mp4 -vf scale=1280:-2 -r 30 -c:v libx264 -crf 26 -preset slow -pix_fmt yuv420p -c:a aac -b:a 128k -movflags +faststart video3d/fight20_r4_40_mslcam_sound_share.mp4
echo PIPELINE DONE
