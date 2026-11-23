#!/bin/bash
# Batch 3, wave 8 (Nov 23, 2026): the final recipe suggested by wave 7.
# Wave 7 (analyze_stress.py): inside the combined recipe the precision bonus hurt
# (-7 [-10, -3]); adding back the observation fix helped (+11 [+6, +16], late
# error 0.55 cm); slower-motor training (motor tau 10-100 ms) helped (+9 [+3, +15])
# and brought motor lag 150 ms to 100 %; lag 0-3 brought delay 4 to 99 % but gust
# 10 m/s to 42 %. Both arms: wave-6 combined recipe (no fixes) + observation fix
# + motor tau 10-100 ms, NO precision bonus, seeds 0-9:
#   w8_final        lag 0-2 (config_b3_rate_idr_drwide_mlag)
#   w8_final_lag3   lag 0-3 (config_b3_rate_idr_drwide_mlag_lag3)
# References: w6_combo_nofix (10 seeds), the PID.
#   bash .../cluster/launch_b3w8.sh [names...]
set -e
S=~/multi-agentCrazyflieLift/code/src/tdmpc2_training/cluster/b3_job.sh
cd $SCRATCH
LOG=$SCRATCH/tdmpc2/batch3/job_ids.txt
DECAY="world_model.lr_decay=True world_model.lr_decay_total_steps=1000000"
COMBO="encoder.encoder_dim=512 world_model.latent_dim=512 env.num_envs=32 env.utd_ratio=1.0 seed_steps=512 env.task.wind_max=3.0 tdmpc2.temperature=0.5 $DECAY"
FINAL="$COMBO +env.task.obs_command=latest"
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
  id=$(sbatch --parsable --array=$seeds --job-name=b3-$name-stress --time=1:30:00 --dependency=afterany:$id \
       --export=ALL,MODE=stress,BATCH=batch3/$name $S 2>/dev/null)
  echo "$(date -Is) $name stress tests: $id" | tee -a $LOG
}
ALL_ARGS="$*"
pick() { [ -z "$ALL_ARGS" ] || [[ " $ALL_ARGS " == *" $1 "* ]]; }
DW=config_b3_rate_idr_drwide; P="500000 1000000"
pick w8_final      && submit_run w8_final      ${SEEDS:-0-9} ${DW}_mlag      "$FINAL" $P
pick w8_final_lag3 && submit_run w8_final_lag3 ${SEEDS:-0-9} ${DW}_mlag_lag3 "$FINAL" $P
true
