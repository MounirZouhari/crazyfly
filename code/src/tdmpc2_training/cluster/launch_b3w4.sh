#!/bin/bash
# Batch 3, wave 4: the wave-3 recipe (width 256, DR + lag + memory, TD-MPC2
# fixes, LR decay, 16 drones at utd 1) flown with the REAL drone's commands:
# thrust + body rates through a simulated Crazyflie firmware rate controller
# (rate_control.py, config_b3_rate.yaml) (Nov 20, 2026). 5 seeds each.
#   w4_rate            rate commands, nominal inner loop (motor lag 20 ms)
#   w4_rate_idr        + inner-loop randomisation: motor lag 10-50 ms, loop
#                        strength x0.7-1.4 (the parts of the real drone's inner
#                        loop that are not known)
#   w4_rate_idr_wind2  + wind 0-2 m/s (wave 3 failed at 2 m/s steady wind)
#   w4_rate_idr_b256   + batch 256 (the official TD-MPC2 batch; ours is 64)
# Reference: w3_w256_dr_fix_decay (same recipe, torque commands).
#   bash .../cluster/launch_b3w4.sh [names...]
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

# Inner-loop ranges live in config_b3_rate_idr.yaml: sbatch --export splits EXTRA on commas.
pick w4_rate           && submit_run w4_rate           config_b3_rate "$FAST $FIX $DECAY" 1000000
pick w4_rate_idr       && submit_run w4_rate_idr       config_b3_rate_idr "$FAST $FIX $DECAY" 1000000
pick w4_rate_idr_wind2 && submit_run w4_rate_idr_wind2 config_b3_rate_idr "$FAST $FIX $DECAY env.task.wind_max=2.0" 1000000
pick w4_rate_idr_b256  && submit_run w4_rate_idr_b256  config_b3_rate_idr "$FAST $FIX $DECAY tdmpc2.batch_size=256" 1000000
true
