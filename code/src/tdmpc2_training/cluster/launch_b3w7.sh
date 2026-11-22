#!/bin/bash
# Batch 3, wave 7 (Nov 22, 2026). Wave 6 findings (analyze_stress.py, 09:40):
#  * the combined recipe WITHOUT the TD-MPC2 fixes was the most robust model so
#    far (stress score 72 % vs 51 % for w4_rate_idr, 47 % for the cascaded PID);
#    with the fixes it was 6 points lower [+3, +10], almost all from command
#    delay (delay 3: +31, delay 4: +55 without fixes).
#  * the precision bonus 0.01 / 3 cm cut late error 1.6 -> 0.8 cm AND raised the
#    stress score +12 [+6, +18].
# Wave 7 arms (all: combined recipe, no fixes, + precision bonus 0.01 / 3 cm):
#   w7_best              the candidate final recipe, seeds 0-9
#   w7_best_plus_<fix>   adds ONE fix back (obs, drop, ent, eps, cont, fresh),
#                        seeds 0-4: which fix costs the delay robustness?
#   w7_best_lag3         command lag 0-3 in training (PID gap at delay 3-4)
#   w7_best_mlag         motor time constant 10-100 ms (PID gap at motor lag 150 ms)
#   bash .../cluster/launch_b3w7.sh [names...]
set -e
S=~/multi-agentCrazyflieLift/code/src/tdmpc2_training/cluster/b3_job.sh
cd $SCRATCH
LOG=$SCRATCH/tdmpc2/batch3/job_ids.txt
DECAY="world_model.lr_decay=True world_model.lr_decay_total_steps=1000000"
COMBO="encoder.encoder_dim=512 world_model.latent_dim=512 env.num_envs=32 env.utd_ratio=1.0 seed_steps=512 env.task.wind_max=3.0 tdmpc2.temperature=0.5 $DECAY"
BEST="$COMBO +env.task.precision_weight=0.01 +env.task.precision_scale=0.03"
declare -A FIXES=(
  [obs]="+env.task.obs_command=latest"
  [drop]="tdmpc2.q_dropout_off=True"
  [ent]="tdmpc2.official_entropy=True"
  [eps]="world_model.policy_adam_eps=1e-5"
  [cont]="world_model.predict_continues=True tdmpc2.continue_loss_scale=1.0"
  [fresh]="fresh_plan_after_reset=True"
)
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
pick w7_best && submit_run w7_best ${SEEDS:-0-9} $DW "$BEST" $P
for f in obs drop ent eps cont fresh; do
  pick w7_best_plus_$f && submit_run w7_best_plus_$f ${SEEDS:-0-4} $DW "$BEST ${FIXES[$f]}" $P
done
pick w7_best_lag3 && submit_run w7_best_lag3 ${SEEDS:-0-4} ${DW}_lag3 "$BEST" $P
pick w7_best_mlag && submit_run w7_best_mlag ${SEEDS:-0-4} ${DW}_mlag "$BEST" $P
true
