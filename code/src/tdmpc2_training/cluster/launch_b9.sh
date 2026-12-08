#!/bin/bash
# Batch 3, wave 9 (Dec 8, 2026): the flown medium recipe retrained for the REAL drone's delay,
# and a target-following version. Recipe = w4_rate_idr_nofix (config_b3_rate_idr, width 256,
# 16 drones, utd 1, LR decay over 1M, NO TD-MPC2 fixes), the model that flew on Dec 7.
# Changes (only env.task): command lag 0-4 or 0-8 steps (was 0-1), motor time constant
# 10-100 ms (was 10-50), and for follow_* a moving target (peak 0.1-1.0 m/s, 30 % still).
# 11 seeds (0-10) per arm. After training each seed gets task_eval --all, stress_eval, stress_eval
# --set real (measured delays, 64x2) and follow_eval (64x2 planner, the laptop's). References: the flown recipe's existing seeds
# (w4_rate_idr_nofix 0-4) and the small model (w4_rate_idr_w128 0-4) get follow_eval too.
#   bash .../cluster/launch_b9.sh [names...]
set -e
S=~/multi-agentCrazyflieLift/code/src/tdmpc2_training/cluster/b3_job.sh
cd $SCRATCH
LOG=$SCRATCH/tdmpc2/batch3/job_ids.txt
FAST="encoder.encoder_dim=256 world_model.latent_dim=256 env.num_envs=16 env.utd_ratio=1.0 seed_steps=512"
DECAY="world_model.lr_decay=True world_model.lr_decay_total_steps=1000000"
TIME=${TIME:-3:00:00}
SEEDS=${SEEDS:-0-10}

submit_run() {   # name config
  local name=$1 config=$2 dep="" id
  for steps in 500000 1000000; do
    id=$(sbatch --parsable --array=$SEEDS --time=$TIME --job-name=b9-$name $dep \
         --export=ALL,MODE=train,CONFIG=$config,BATCH=batch3/$name,STEPS=$steps,EXTRA="$FAST $DECAY" $S)
    echo "$(date -Is) $name train to $steps: $id (seeds $SEEDS, config $config, extra '$FAST $DECAY')" | tee -a $LOG
    dep="--dependency=aftercorr:$id"
  done
  for mode in follow eval stress realstress; do
    id2=$(sbatch --parsable --array=$SEEDS --job-name=b9-$name-$mode --time=3:00:00 $dep \
          --export=ALL,$(test_env $mode),BATCH=batch3/$name,EXPECT_STEPS=1000000 $S)
    echo "$(date -Is) $name $mode tests: $id2" | tee -a $LOG
  done
}
test_env() {   # realstress = stress_eval --set real with the laptop's 64x2 planner
  if [ "$1" = realstress ]; then echo "MODE=stress,STRESS_SET=real,STRESS_MODES=plan64x2"; else echo "MODE=$1"; fi
}
reference() {   # existing run: follow_eval and the real-delay stress set only
  local name=$1 seeds=$2 mode id
  for mode in follow realstress; do
    id=$(sbatch --parsable --array=$seeds --job-name=b9-ref-$name-$mode --time=3:00:00 \
         --export=ALL,$(test_env $mode),BATCH=batch3/$name,EXPECT_STEPS=1000000 $S)
    echo "$(date -Is) reference $name $mode tests: $id (seeds $seeds)" | tee -a $LOG
  done
}
ALL_ARGS="$*"
pick() { [ -z "$ALL_ARGS" ] || [[ " $ALL_ARGS " == *" $1 "* ]]; }

pick w9_lag4        && submit_run w9_lag4        config_b9_lag4
pick w9_lag8        && submit_run w9_lag8        config_b9_lag8
pick w9_follow_lag4 && submit_run w9_follow_lag4 config_b9_follow_lag4
pick w9_follow_lag8 && submit_run w9_follow_lag8 config_b9_follow_lag8
pick ref            && reference w4_rate_idr_nofix 0-4 && reference w4_rate_idr_w128 0-4
true
