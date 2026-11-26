#!/bin/bash
# reference witnesses for the second test batch (set e1b): IKLink now (CPU), the beam search after the E1 chain has left the GPU
cd "$(dirname "$0")/.."
export AUG_SET=e1b; L=augment/runs/e1b; mkdir -p $L
python -m augment.e0 ref iklink > $L/augment_e0_ref_iklink.log 2>&1; echo "iklink done $(date '+%H:%M:%S')" >> $L/ref.log
until grep -q "chain done" augment/runs/e1/chain.log; do sleep 60; done
python -m augment.e0 ref beam > $L/augment_e0_ref_beam.log 2>&1; echo "beam done $(date '+%H:%M:%S')" >> $L/ref.log
python -m augment.plane_e0 0.01 q4 sheets point > $L/table_test_with_refs.log 2>&1; echo "refs done $(date '+%H:%M:%S')" >> $L/ref.log
