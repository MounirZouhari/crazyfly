#!/bin/bash
# Batch 3, wave 3: the final recipe, trained fast (Nov 19, 2026).
# Width 256 + domain randomisation, lag and memory (H3b) + every TD-MPC2 fix +
# the observation with the command just sent, collected from 16 drones per
# step with all updates (utd 1: the same algorithm as one drone, ~3.7x faster;
# analyze_parallel.py). 5 seeds each:
#   w3_final_const   constant learning rate, 1M steps     (the recipe as is)
#   w3_final_decay   learning rate decays to 10% over the second half, 1M
#   w3_final_decay2M same decay over 2M steps (width 256 was still improving at 1M)
# Questions: does late decay damp the end-of-training wobble (final snapshot
# close to the best)? does a longer, settled run beat 1M?
#   bash .../cluster/launch_b3w3.sh [names...]
set -e
S=~/multi-agentCrazyflieLift/code/src/tdmpc2_training/cluster/b3_job.sh
SEEDS=${SEEDS:-0-4}
cd $SCRATCH
LOG=$SCRATCH/tdmpc2/batch3/job_ids.txt
FIX="tdmpc2.q_dropout_off=True tdmpc2.official_entropy=True world_model.policy_adam_eps=1e-5 world_model.predict_continues=True tdmpc2.continue_loss_scale=1.0 fresh_plan_after_reset=True"
RECIPE="+env.task.obs_command=latest encoder.encoder_dim=256 world_model.latent_dim=256 env.num_envs=16 env.utd_ratio=1.0 seed_steps=512 save_interval_steps=51200 $FIX"

submit_run() {   # name config extra steps...
  local name=$1 config=$2 extra=$3; shift 3
  local dep="" id
  for steps in "$@"; do
    id=$(sbatch --parsable --array=$SEEDS --job-name=b3-$name $dep \
         --export=ALL,MODE=train,CONFIG=$config,BATCH=batch3/$name,STEPS=$steps,EXTRA="$extra" $S 2>/dev/null)
    echo "$(date -Is) $name train to $steps: $id (seeds $SEEDS, config $config, extra '$extra')" | tee -a $LOG
    dep="--dependency=afterany:$id"
  done
  id=$(sbatch --parsable --array=$SEEDS --job-name=b3-$name-eval --time=2:00:00 $dep \
       --export=ALL,MODE=eval,BATCH=batch3/$name,EXPECT_STEPS=${@: -1} $S 2>/dev/null)
  echo "$(date -Is) $name tests: $id" | tee -a $LOG
}
ALL_ARGS="$*"
pick() { [ -z "$ALL_ARGS" ] || [[ " $ALL_ARGS " == *" $1 "* ]]; }

pick w3_final_const   && submit_run w3_final_const config_b3_dr_lag_memory "$RECIPE" 1000000
pick w3_final_decay   && submit_run w3_final_decay config_b3_dr_lag_memory "$RECIPE world_model.lr_decay=True world_model.lr_decay_total_steps=1000000" 1000000
pick w3_final_decay2M && submit_run w3_final_decay2M config_b3_dr_lag_memory "$RECIPE world_model.lr_decay=True world_model.lr_decay_total_steps=2000000 buffer_size=2000000" 1000000 2000000
true
