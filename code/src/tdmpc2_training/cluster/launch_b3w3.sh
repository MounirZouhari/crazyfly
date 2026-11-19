#!/bin/bash
# Batch 3, wave 3: width 256 trained fast, 16 drones per step with all
# updates (utd 1: the same algorithm as one drone, ~3.7x faster in wall-clock;
# analyze_parallel.py) (Nov 19, 2026). 5 seeds each.
#
# Why a 2x2 and not one "final recipe": in wave 1/2 (one drone, 3-5 seeds)
# width 256 alone (no domain randomisation, no TD-MPC2 fixes) was the best
# model (best snapshot 100/100/94, final 96/81/88, steady 1 m/s wind 100%),
# while adding DR+lag+memory and the fixes to width 256 gave best 99/100/79 and
# final 66/66/58. The fixes kept the best snapshot (+8 [-8, +27] over D) but
# lowered the final one at one drone (-25 [-60, +12]); at 8 drones with all
# updates they raised it (22/17/17 -> 58/61/33). So each factor is tested at the
# setting we will actually use:
#   w3_w256              width 256                          (wave-1 winner, now 16 drones)
#   w3_w256_fix          + TD-MPC2 fixes, latest command in the observation
#   w3_w256_dr           + domain randomisation, lag, memory (H3b)
#   w3_w256_dr_fix       + both                             (the planned recipe)
#   w3_w256_dr_fix_decay + both + learning rate to 10% over the second half
#                          (does a settling learning rate damp the end-of-training wobble?)
#   bash .../cluster/launch_b3w3.sh [names...]
set -e
S=~/multi-agentCrazyflieLift/code/src/tdmpc2_training/cluster/b3_job.sh
SEEDS=${SEEDS:-0-4}
cd $SCRATCH
LOG=$SCRATCH/tdmpc2/batch3/job_ids.txt
FIX="+env.task.obs_command=latest tdmpc2.q_dropout_off=True tdmpc2.official_entropy=True world_model.policy_adam_eps=1e-5 world_model.predict_continues=True tdmpc2.continue_loss_scale=1.0 fresh_plan_after_reset=True"
FAST="encoder.encoder_dim=256 world_model.latent_dim=256 env.num_envs=16 env.utd_ratio=1.0 seed_steps=512"
DECAY="world_model.lr_decay=True world_model.lr_decay_total_steps=1000000"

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

pick w3_w256              && submit_run w3_w256              config_b3_parallel      "$FAST" 1000000
pick w3_w256_fix          && submit_run w3_w256_fix          config_b3_parallel      "$FAST $FIX" 1000000
pick w3_w256_dr           && submit_run w3_w256_dr           config_b3_dr_lag_memory "$FAST" 1000000
pick w3_w256_dr_fix       && submit_run w3_w256_dr_fix       config_b3_dr_lag_memory "$FAST $FIX" 1000000
pick w3_w256_dr_fix_decay && submit_run w3_w256_dr_fix_decay config_b3_dr_lag_memory "$FAST $FIX $DECAY" 1000000
true
