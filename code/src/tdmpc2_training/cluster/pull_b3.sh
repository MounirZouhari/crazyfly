#!/bin/bash
# Copy Batch 3 results (and D's Batch 3 tests) from Narval, without
# checkpoints, snapshots or replay buffers. From the repository root, with a
# working `ssh narval`:
#   bash code/src/tdmpc2_training/cluster/pull_b3.sh
set -e
FILES=(--include='*/' --include='learning_curve.csv' --include='launches.jsonl' --include='job_ids.txt'
       --include='.hydra/***' --include='evaluation*/***' --include='disturbances*/***'
       --include='snapshot_evaluation*/***' --include='gpu_usage.csv' --include='tensorboard/***'
       --include='*.log' --exclude='*')
mkdir -p outputs/batch3
rsync -am "${FILES[@]}" narval:/scratch/mounirz/tdmpc2/batch3/ outputs/batch3/
rsync -am --include='*/' --include='*_b3/***' --exclude='*' \
  narval:/scratch/mounirz/tdmpc2/batch2/random_start_small_1M/ outputs/batch2/random_start_small_1M/
echo "Pulled. Runs with final tests:"
for d in outputs/batch3/*/; do
  echo "  $(basename $d): $(ls -d $d/seed_*/evaluation 2>/dev/null | wc -l) of $(ls -d $d/seed_* 2>/dev/null | wc -l)"
done
