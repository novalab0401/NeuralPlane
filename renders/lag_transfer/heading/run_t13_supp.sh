#!/bin/bash
# Supplementary runs for the formal report (2026-12-13). Same policy as T1-3 (results/t13/actor_used.pt), nothing retrained.
#  A. perturbation-size sweep: LAG vs LAG with wind +-{1e-10,1e-11,1e-12,1e-13} ft/s (T1-3 used 1e-9), seeds 1000-1199
#  B. same-code baseline: NeuralPlane on the CPU (seeds 1000-1199) vs the T1-3 NeuralPlane GPU run
#  C. independent repeat on new start conditions, seeds 2000-2199: LAG, LAG floor (1e-9), NeuralPlane GPU
# Results: results/t13_supp/ (new folder; T1-3 files are not touched). Log: results/t13_supp/run.log
set -u
PY=/home/jaeho/anaconda3/envs/Neuralplane/bin/python
NP=/home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane
LAG=/home/jaeho/jaeho_ws/f16_combat/src/LAG
H=$NP/renders/lag_transfer/heading
ACT=$H/results/t13/actor_used.pt
OUT=$H/results/t13_supp
F="CDdHT\|owner of\|NVML\|raw_cnt\|Warning\|JSBSim\|^$\|startup\|JSBSim-ML"
mkdir -p $OUT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
K=8; PER=25; STEPS=1000
lagrun() { # seed0 perturb tag
  cd $LAG
  for k in $(seq 0 $((K - 1))); do
    s=$(($1 + k * PER))
    if [ "$2" = "0" ]; then P=""; else P="perturb=$2"; fi
    $PY $H/lag_side.py mode=policy actor=$ACT seed=$s n=$PER steps=$STEPS $P out=$OUT/${3}_$k.npz 2>&1 | grep -v "$F" > $OUT/${3}_$k.log &
  done
}
echo "$(date) start" | tee -a $OUT/run.log
cd $NP; (OMP_NUM_THREADS=4 $PY $H/np_side.py mode=policy actor=$ACT seed=1000 n=200 steps=$STEPS device=cpu out=$OUT/np_cpu_s1000.npz 2>&1 | grep -v "NVML\|raw_cnt" | tail -2 > $OUT/np_cpu_s1000.log) &
NPCPU=$!
lagrun 1000 1e-11 sweep1e-11_s1000; lagrun 1000 1e-13 sweep1e-13_s1000
wait $(jobs -p | grep -v "^$NPCPU$") 2>/dev/null; while [ $(jobs -rp | wc -l) -gt 1 ]; do sleep 10; done
echo "$(date) wave 1 done (1e-11, 1e-13)" | tee -a $OUT/run.log
lagrun 1000 1e-10 sweep1e-10_s1000; lagrun 1000 1e-12 sweep1e-12_s1000
while [ $(jobs -rp | wc -l) -gt 1 ]; do sleep 10; done
echo "$(date) wave 2 done (1e-10, 1e-12)" | tee -a $OUT/run.log
lagrun 2000 0 lag_s2000; lagrun 2000 1e-9 floor_s2000
cd $NP; $PY $H/np_side.py mode=policy actor=$ACT seed=2000 n=200 steps=$STEPS device=cuda out=$OUT/np_gpu_s2000.npz 2>&1 | grep -v "NVML\|raw_cnt" | tail -2 > $OUT/np_gpu_s2000.log
wait
echo "$(date) all runs done" | tee -a $OUT/run.log
