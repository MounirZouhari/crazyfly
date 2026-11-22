#!/bin/bash
# Batch 3, wave 4: the wave-3 recipe (width 256, DR + lag + memory, TD-MPC2
# fixes, LR decay, 16 drones at utd 1) flown with the REAL drone's commands:
# thrust + body rates through a simulated Crazyflie firmware rate controller
# (rate_control.py, config_b3_rate.yaml). Revised Nov 22, 2026: 10 seeds for
# the core arms, 5 for the side questions.
#
# Core (seeds 0-9):
#   w4_rate              rate commands, nominal inner loop (motor lag 20 ms)
#   w4_rate_idr          + inner-loop randomisation: motor lag 10-50 ms, loop
#                          strength x0.7-1.4 (unknown parts of the real drone)
#   w4_rate_idr_wind2    + wind 0-2 m/s (wave 3 failed at 2 m/s steady wind)
#   w4_rate_idr_b256     + batch 256 (official TD-MPC2 batch; ours is 64)
#   w4_torque            the wave-3 torque recipe re-run on seeds 0-9 (reference
#                          on the same code and seeds)
# Side questions (seeds 0-4), each one change from w4_rate_idr:
#   w4_rate_idr_nodecay  no LR decay        (is decay still needed?)
#   w4_rate_idr_nofix    no TD-MPC2 fixes   (are the fixes still needed?)
#   w4_rate_idr_smooth   smoothness penalty w = 0.001 (real motors like smooth commands)
#   w4_rate_idr_rmax1    body rates +-1 rad/s   (default +-2)
#   w4_rate_idr_rmax4    body rates +-4 rad/s
#   w4_rate_idr_w128     width 128 (D's size: faster on the laptop CPU)
#   w4_rate_idr_2M       2M steps, decay over 2M (does longer training help?)
#   w4_torque_wind2      torque recipe + wind 0-2 (separates the wind effect
#                          from the command type)
#   bash .../cluster/launch_b3w4.sh [names...]
set -e
S=~/multi-agentCrazyflieLift/code/src/tdmpc2_training/cluster/b3_job.sh
cd $SCRATCH
LOG=$SCRATCH/tdmpc2/batch3/job_ids.txt
FIX="+env.task.obs_command=latest tdmpc2.q_dropout_off=True tdmpc2.official_entropy=True world_model.policy_adam_eps=1e-5 world_model.predict_continues=True tdmpc2.continue_loss_scale=1.0 fresh_plan_after_reset=True"
FAST="encoder.encoder_dim=256 world_model.latent_dim=256 env.num_envs=16 env.utd_ratio=1.0 seed_steps=512"
F128="encoder.encoder_dim=128 world_model.latent_dim=128 env.num_envs=16 env.utd_ratio=1.0 seed_steps=512"
DECAY="world_model.lr_decay=True world_model.lr_decay_total_steps=1000000"
DECAY2M="world_model.lr_decay=True world_model.lr_decay_total_steps=2000000"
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
C=0-9; Q=0-4
R=config_b3_rate; RI=config_b3_rate_idr; T=config_b3_dr_lag_memory
P1="500000 1000000"

pick w4_rate             && submit_run w4_rate             $C $R  "$FAST $FIX $DECAY" $P1
pick w4_rate_idr         && submit_run w4_rate_idr         $C $RI "$FAST $FIX $DECAY" $P1
pick w4_rate_idr_wind2   && submit_run w4_rate_idr_wind2   $C $RI "$FAST $FIX $DECAY env.task.wind_max=2.0" $P1
pick w4_rate_idr_b256    && submit_run w4_rate_idr_b256    $C $RI "$FAST $FIX $DECAY tdmpc2.batch_size=256" $P1
pick w4_torque           && submit_run w4_torque           $C $T  "$FAST $FIX $DECAY" $P1
pick w4_rate_idr_nodecay && submit_run w4_rate_idr_nodecay $Q $RI "$FAST $FIX" $P1
pick w4_rate_idr_nofix   && submit_run w4_rate_idr_nofix   $Q $RI "$FAST $DECAY" $P1
pick w4_rate_idr_smooth  && submit_run w4_rate_idr_smooth  $Q $RI "$FAST $FIX $DECAY +env.task.smooth_weight=0.001" $P1
pick w4_rate_idr_rmax1   && submit_run w4_rate_idr_rmax1   $Q ${RI}_rmax1 "$FAST $FIX $DECAY" $P1
pick w4_rate_idr_rmax4   && submit_run w4_rate_idr_rmax4   $Q ${RI}_rmax4 "$FAST $FIX $DECAY" $P1
pick w4_rate_idr_w128    && submit_run w4_rate_idr_w128    $Q $RI "$F128 $FIX $DECAY" $P1
pick w4_rate_idr_2M      && submit_run w4_rate_idr_2M      $Q $RI "$FAST $FIX $DECAY2M" 500000 1000000 1500000 2000000
pick w4_torque_wind2     && submit_run w4_torque_wind2     $Q $T  "$FAST $FIX $DECAY env.task.wind_max=2.0" $P1
true
