#!/bin/bash
# Development requests through the three stages; settings by environment variables (MG_*), tag of the output by AUG_MG_TAG.
cd "$(dirname "$0")/../.."; R=$PWD/augment/runs/mg_official; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/home/lqin/miniconda3/envs/one/bin/python -m augment.mg_official.prep dev > /dev/null
(cd /tmp && /home/lqin/ext/mimicgen_official/env/bin/python $OLDPWD/augment/mg_official/sim.py run $R/dev_in.npz $R/dev_out${AUG_MG_TAG}_0.npz 0 99 2>&1 | grep 'failed\|done\|Error' | tail -5)
/home/lqin/miniconda3/envs/one/bin/python -m augment.mg_official.judge dev 2>&1 | tail -13
