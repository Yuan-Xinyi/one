#!/bin/bash
# Formal run of the official-MimicGen baseline on one test batch (settings: reports/augment_mimic_official_settings_1128_zh.md).
#   ./augment/mg_official/run.sh e1 [processes]
cd "$(dirname "$0")/../.."; S=$1; NP=${2:-16}; R=$PWD/augment/runs/mg_official; SIM=$PWD/augment/mg_official/sim.py
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 AUG_MG_H=0.0005 MG_INTERP=25 MG_FIXED=100 MG_FRICTION=0 MG_HOLD=20 MG_NOISE=0.0
AUG_SET=$S /home/lqin/miniconda3/envs/one/bin/python -m augment.mg_official.prep set > $R/${S}_prep.log 2>&1
N=$(/home/lqin/miniconda3/envs/one/bin/python -c "import numpy as np; print(len(np.load('$R/${S}_in.npz')['off']) - 1)")
C=$(( (N + 4 * NP - 1) / (4 * NP) )); pids=""          # four chunks per process, interleaved by a queue, so that the long requests are spread
seq 0 $C $((N - 1)) > $R/${S}_chunks.txt
(cd /tmp && cat $R/${S}_chunks.txt | xargs -P $NP -I{} sh -c "/home/lqin/ext/mimicgen_official/env/bin/python $SIM run $R/${S}_in.npz $R/${S}_out_{}.npz {} \$(( {} + $C )) > $R/${S}_sim_{}.log 2>&1")
AUG_SET=$S /home/lqin/miniconda3/envs/one/bin/python -m augment.mg_official.judge set > $R/${S}_judge.log 2>&1
echo "DONE $S $(date +%H:%M:%S)" >> $R/chain.log
