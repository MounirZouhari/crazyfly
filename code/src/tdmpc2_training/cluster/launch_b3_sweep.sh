#!/bin/bash
# Batch 3: parallel-collection sweep (Nov 19, 2026). D's task and the small
# model with every TD-MPC2 fix (as wave 2), N drones per step, two update rules:
#   utd 1    : N updates per N collected steps (same algorithm as 1 drone)
#   utd 0.25 : N/4 updates per N steps (faster; fewer updates per step)
# N = 1 is w2_d_fixed, N = 8 and 32 (utd 1; 32 at 0.25) are already in wave 2;
# this adds N = 2, 4, 16, 64, 128 (both rules; N = 2 at 0.25 would round to
# 0.5 and is skipped), N = 8 at 0.25, and seeds 3-4 for the wave-2 points,
# so every point has 5 seeds. Step counts must be multiples of N (orbax saves
# only when step % interval == 0): checkpoints every 51,200 steps,
# seed_steps 512, and 1,024,000 steps for N = 128 (1,000,000 otherwise).
#   bash .../cluster/launch_b3_sweep.sh
set -e
S=~/multi-agentCrazyflieLift/code/src/tdmpc2_training/cluster/b3_job.sh
cd $SCRATCH
LOG=$SCRATCH/tdmpc2/batch3/job_ids.txt
FIX="tdmpc2.q_dropout_off=True tdmpc2.official_entropy=True world_model.policy_adam_eps=1e-5 world_model.predict_continues=True tdmpc2.continue_loss_scale=1.0 fresh_plan_after_reset=True"

submit_run() {   # name seeds config extra steps...
  local name=$1 seeds=$2 config=$3 extra=$4; shift 4
  local dep="" id
  for steps in "$@"; do
    id=$(sbatch --parsable --array=$seeds --job-name=b3-$name $dep \
         --export=ALL,MODE=train,CONFIG=$config,BATCH=batch3/$name,STEPS=$steps,EXTRA="$extra" $S 2>/dev/null)
    echo "$(date -Is) $name train to $steps: $id (seeds $seeds, config $config, extra '$extra')" | tee -a $LOG
    dep="--dependency=afterany:$id"
  done
  id=$(sbatch --parsable --array=$seeds --job-name=b3-$name-eval --time=2:00:00 $dep \
       --export=ALL,MODE=eval,BATCH=batch3/$name,EXPECT_STEPS=${@: -1} $S 2>/dev/null)
  echo "$(date -Is) $name tests: $id" | tee -a $LOG
}
par() { echo "+env.task.obs_command=latest env.num_envs=$1 seed_steps=512 save_interval_steps=51200 env.utd_ratio=$2 $FIX"; }

for N in 2 4 16 64 128; do
  STEPS=1000000; [ $N -eq 128 ] && STEPS=1024000
  submit_run w2_sweep_n${N}_u1 0-4 config_b3_parallel "$(par $N 1.0)" $STEPS
  [ $N -ge 4 ] && submit_run w2_sweep_n${N}_uq 0-4 config_b3_parallel "$(par $N 0.25)" $STEPS
done
submit_run w2_sweep_n8_uq 0-4 config_b3_parallel "$(par 8 0.25)" 1000000
# seeds 3-4 for the wave-2 points (same settings as launch_b3w2.sh)
submit_run w2_d_fixed 3-4 config_batch2_random_start_small "+env.task.obs_command=latest $FIX" 500000 1000000
submit_run w2_d_fixed_p8 3-4 config_b3_parallel "+env.task.obs_command=latest $FIX" 1000000
P32="env.num_envs=32 seed_steps=512 save_interval_steps=51200"
submit_run w2_d_fixed_p32 3-4 config_b3_parallel "+env.task.obs_command=latest $P32 $FIX" 1000000
submit_run w2_d_fixed_p32q 3-4 config_b3_parallel "+env.task.obs_command=latest $P32 env.utd_ratio=0.25 $FIX" 1000000
true
