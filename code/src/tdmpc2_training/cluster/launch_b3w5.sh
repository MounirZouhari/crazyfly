#!/bin/bash
# Batch 3, wave 5 (Nov 22, 2026): what makes the rate-command model BETTER?
# Each arm is ONE change from w4_rate_idr (rate commands, inner-loop DR, width
# 256, 16 drones, utd 1, batch 64, fixes, LR decay, 1M steps), seeds 0-4, so
# every arm is compared with w4_rate_idr seeds 0-4 on the same seeds.
# The winners are combined in wave 6.
#   capacity    w5_w384, w5_w512          wider networks (official TD-MPC2 1M/5M presets
#                                           are hidden 384/512; ours is 256)
#   data use    w5_utd2                   2 updates per environment step
#               w5_n32                    32 drones (more varied data per update)
#   planning    w5_plan256x4              bigger planner while training (128x3 -> 256x4)
#               w5_temp05                 MPPI temperature 0.5 (official value)
#               w5_h5                     planning horizon 5 steps (default 3)
#   robustness  w5_wind3                  wind 0-3 m/s in training (default 0-1)
#               w5_drwide                 mass x0.85-1.15, motor x0.9-1.1, lag 0-2
#   smoothness  w5_smooth3e4              light smoothness penalty 0.0003
#   bash .../cluster/launch_b3w5.sh [names...]
set -e
S=~/multi-agentCrazyflieLift/code/src/tdmpc2_training/cluster/b3_job.sh
cd $SCRATCH
LOG=$SCRATCH/tdmpc2/batch3/job_ids.txt
FIX="+env.task.obs_command=latest tdmpc2.q_dropout_off=True tdmpc2.official_entropy=True world_model.policy_adam_eps=1e-5 world_model.predict_continues=True tdmpc2.continue_loss_scale=1.0 fresh_plan_after_reset=True"
FAST="encoder.encoder_dim=256 world_model.latent_dim=256 env.num_envs=16 env.utd_ratio=1.0 seed_steps=512"
DECAY="world_model.lr_decay=True world_model.lr_decay_total_steps=1000000"
BASE="$FAST $FIX $DECAY"
TIME=${TIME:-3:00:00}
submit_run() {   # name seeds config extra steps...
  local name=$1 seeds=$2 config=$3 extra=$4; shift 4
  local dep="" id
  for steps in "$@"; do
    id=$(sbatch --parsable --array=$seeds --time=$TIME --job-name=b3-$name $dep \
         --export=ALL,MODE=train,CONFIG=$config,BATCH=batch3/$name,STEPS=$steps,EXTRA="$extra" $S 2>/dev/null)
    echo "$(date -Is) $name train to $steps: $id (seeds $seeds, config $config, extra '$extra')" | tee -a $LOG
    dep="--dependency=afterany:$id"
  done
  id=$(sbatch --parsable --array=$seeds --job-name=b3-$name-eval --time=2:00:00 $dep \
       --export=ALL,MODE=eval,BATCH=batch3/$name,EXPECT_STEPS=${@: -1} $S 2>/dev/null)
  echo "$(date -Is) $name tests: $id" | tee -a $LOG
}
ALL_ARGS="$*"
pick() { [ -z "$ALL_ARGS" ] || [[ " $ALL_ARGS " == *" $1 "* ]]; }
Q=${SEEDS:-0-4}; RI=config_b3_rate_idr; P="500000 1000000"
# Later Hydra overrides win, so each arm appends its change to BASE.
pick w5_w384      && submit_run w5_w384      $Q $RI "$BASE encoder.encoder_dim=384 world_model.latent_dim=384" $P
pick w5_w512      && submit_run w5_w512      $Q $RI "$BASE encoder.encoder_dim=512 world_model.latent_dim=512" $P
pick w5_utd2      && submit_run w5_utd2      $Q $RI "$BASE env.utd_ratio=2.0" $P
pick w5_n32       && submit_run w5_n32       $Q $RI "$BASE env.num_envs=32" $P
pick w5_plan256x4 && submit_run w5_plan256x4 $Q $RI "$BASE tdmpc2.population_size=256 tdmpc2.mppi_iterations=4 tdmpc2.num_elites=32" $P
pick w5_temp05    && submit_run w5_temp05    $Q $RI "$BASE tdmpc2.temperature=0.5" $P
pick w5_h5        && submit_run w5_h5        $Q $RI "$BASE tdmpc2.horizon=5" $P
pick w5_wind3     && submit_run w5_wind3     $Q $RI "$BASE env.task.wind_max=3.0" $P
pick w5_drwide    && submit_run w5_drwide    $Q ${RI}_drwide "$BASE" $P
pick w5_smooth3e4 && submit_run w5_smooth3e4 $Q $RI "$BASE +env.task.smooth_weight=0.0003" $P
true
