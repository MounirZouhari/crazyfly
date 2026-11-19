#!/bin/bash
# Batch 3, wave 2 (Nov 19, 2026): the TD-MPC2 fixes (FIX below, all behind
# settings that default to the old behaviour; see RESEARCH_LOG 2026-11-19) and
# the observation that shows the command just sent (obs_command=latest).
# Questions: do the fixes stop the late-training drift (w2_d_fixed vs D)? does
# domain randomisation + lag + memory work once they are in (w2_dr_mem_fixed,
# and at width 256)? does collecting from 8 drones at once keep learning per
# step (w2_d_fixed_p8 / _p8h vs w2_d_fixed: same task and algorithm)?
#   bash .../cluster/launch_b3w2.sh [names...]    (no names: all of wave 2)
set -e
S=~/multi-agentCrazyflieLift/code/src/tdmpc2_training/cluster/b3_job.sh
SEEDS=${SEEDS:-0-2}
cd $SCRATCH
LOG=$SCRATCH/tdmpc2/batch3/job_ids.txt
FIX="tdmpc2.q_dropout_off=True tdmpc2.official_entropy=True world_model.policy_adam_eps=1e-5 world_model.predict_continues=True tdmpc2.continue_loss_scale=1.0 fresh_plan_after_reset=True"

submit_run() {   # name config extra steps...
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

pick w2_d_fixed        && submit_run w2_d_fixed config_batch2_random_start_small "+env.task.obs_command=latest $FIX" 500000 1000000
pick w2_dr_mem_fixed   && submit_run w2_dr_mem_fixed config_b3_dr_lag_memory "+env.task.obs_command=latest $FIX" 500000 1000000
pick w2_dr_mem_fixed_w256 && submit_run w2_dr_mem_fixed_w256 config_b3_dr_lag_memory "+env.task.obs_command=latest encoder.encoder_dim=256 world_model.latent_dim=256 $FIX" 500000 1000000
pick w2_d_fixed_p8     && submit_run w2_d_fixed_p8 config_b3_parallel "+env.task.obs_command=latest $FIX" 1000000
pick w2_d_fixed_p8h    && submit_run w2_d_fixed_p8h config_b3_parallel "+env.task.obs_command=latest env.utd_ratio=0.5 $FIX" 1000000
# 32 drones: max_steps and the checkpoint interval must be multiples of 32
# (orbax saves only when step % interval == 0); seed_steps 512 = 16 x 32.
P32="env.num_envs=32 seed_steps=512 save_interval_steps=51200"
pick w2_d_fixed_p32    && submit_run w2_d_fixed_p32 config_b3_parallel "+env.task.obs_command=latest $P32 $FIX" 1000000
pick w2_d_fixed_p32q   && submit_run w2_d_fixed_p32q config_b3_parallel "+env.task.obs_command=latest $P32 env.utd_ratio=0.25 $FIX" 1000000
true
