#!/bin/bash
# Submit Batch 3, wave 1 (Nov 18-19, 2026). Run on a Narval login node:
#   bash ~/multi-agentCrazyflieLift/code/src/tdmpc2_training/cluster/launch_b3.sh [names...]
# Without names every experiment below is submitted. Each run: 2 training
# pieces of 500k steps (3 h limit each; the second resumes from the first's
# checkpoint), then the tests (task_eval.py --all). Pieces chain with afterany
# so a piece that hits its time limit still lets the next one resume.
# Job ids are appended to $SCRATCH/tdmpc2/batch3/job_ids.txt.
set -e
S=~/multi-agentCrazyflieLift/code/src/tdmpc2_training/cluster/b3_job.sh
SEEDS=${SEEDS:-0-2}
mkdir -p $SCRATCH/tdmpc2/batch3
cd $SCRATCH
LOG=$SCRATCH/tdmpc2/batch3/job_ids.txt

submit_run() {   # name config extra pieces(steps list)
  local name=$1 config=$2 extra=$3; shift 3
  local dep="" id
  for steps in "$@"; do
    id=$(sbatch --parsable --array=$SEEDS --job-name=b3-$name $dep \
         --export=ALL,MODE=train,CONFIG=$config,BATCH=batch3/$name,STEPS=$steps,EXTRA="$extra" $S)
    echo "$(date -Is) $name train to $steps: $id (seeds $SEEDS, config $config, extra '$extra')" | tee -a $LOG
    dep="--dependency=afterany:$id"
  done
  id=$(sbatch --parsable --array=$SEEDS --job-name=b3-$name-eval --time=2:00:00 $dep \
       --export=ALL,MODE=eval,BATCH=batch3/$name,EXPECT_STEPS=${@: -1} $S)
  echo "$(date -Is) $name tests: $id" | tee -a $LOG
}

ALL_ARGS="$*"
pick() { [ -z "$ALL_ARGS" ] || [[ " $ALL_ARGS " == *" $1 "* ]]; }

pick dr_lag            && submit_run dr_lag config_b3_dr_lag "" 500000 1000000
pick dr_lag_memory     && submit_run dr_lag_memory config_b3_dr_lag_memory "" 500000 1000000
pick smooth_w0.001     && submit_run smooth_w0.001 config_b3_smooth "env.task.smooth_weight=0.001" 500000 1000000
pick smooth_w0.003     && submit_run smooth_w0.003 config_b3_smooth "env.task.smooth_weight=0.003" 500000 1000000
pick parallel8         && submit_run parallel8 config_b3_parallel "" 1000000
pick parallel8_utd05   && submit_run parallel8_utd05 config_b3_parallel "env.utd_ratio=0.5" 1000000
pick width_64          && submit_run width_64 config_batch2_random_start_small "+env.task={} encoder.encoder_dim=64 world_model.latent_dim=64" 500000 1000000
pick width_256         && submit_run width_256 config_batch2_random_start_small "+env.task={} encoder.encoder_dim=256 world_model.latent_dim=256" 500000 1000000
# D (Batch 2) on the Batch 3 tests: disturbances incl. lag and combined, every
# snapshot with the reward per step. Results in *_b3 folders, seeds 0-10.
if pick d_tests; then
  id=$(sbatch --parsable --array=0-10 --job-name=b3-d-tests --time=2:00:00 \
       --export=ALL,MODE=eval,BATCH=batch2/random_start_small_1M $S)
  echo "$(date -Is) D Batch 3 tests: $id" | tee -a $LOG
fi
true
