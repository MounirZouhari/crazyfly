#!/bin/bash
# Batch 3: which TD-MPC2 fix stops the collapse with 16 drones? (Nov 22, 2026)
# Wave 3 found that width 256 at 16 drones collapses without the fixes (final
# 27/26/23 %) and works with all of them (final 62/66/45 %, best 100/94/79 %),
# while the same model at one drone is excellent without any fix.
# Same setting as w3_w256 / w3_w256_fix (config_b3_parallel, width 256,
# 16 drones, utd 1, no DR, no LR decay), 5 seeds, one fix at a time:
#   fa_only_X   only fix X on    (is X enough?)        vs w3_w256 (none)
#   fa_no_X     every fix but X  (is X necessary?)     vs w3_w256_fix (all)
# Fixes: obs = observation shows the command just sent; drop = no value
# dropout in targets/planning; ent = official entropy strength; eps = policy
# Adam eps 1e-5; cont = model predicts crashes (episode ends); fresh = new
# plan after a reset.
#   bash .../cluster/launch_b3_fixabl.sh [names...]
set -e
S=~/multi-agentCrazyflieLift/code/src/tdmpc2_training/cluster/b3_job.sh
SEEDS=${SEEDS:-0-4}
cd $SCRATCH
LOG=$SCRATCH/tdmpc2/batch3/job_ids.txt
FAST="encoder.encoder_dim=256 world_model.latent_dim=256 env.num_envs=16 env.utd_ratio=1.0 seed_steps=512"
declare -A FX=(
  [obs]="+env.task.obs_command=latest"
  [drop]="tdmpc2.q_dropout_off=True"
  [ent]="tdmpc2.official_entropy=True"
  [eps]="world_model.policy_adam_eps=1e-5"
  [cont]="world_model.predict_continues=True tdmpc2.continue_loss_scale=1.0"
  [fresh]="fresh_plan_after_reset=True"
)
ORDER="obs drop ent eps cont fresh"
ALL_ARGS="$*"
pick() { [ -z "$ALL_ARGS" ] || [[ " $ALL_ARGS " == *" $1 "* ]]; }
submit() {   # name extra
  local name=$1 extra=$2 id
  id=$(sbatch --parsable --array=$SEEDS --job-name=b3-$name \
       --export=ALL,MODE=train,CONFIG=config_b3_parallel,BATCH=batch3/$name,STEPS=1000000,EXTRA="$extra" $S 2>/dev/null)
  echo "$(date -Is) $name train to 1000000: $id (seeds $SEEDS, config config_b3_parallel, extra '$extra')" | tee -a $LOG
  id=$(sbatch --parsable --array=$SEEDS --job-name=b3-$name-eval --time=2:00:00 --dependency=aftercorr:$id \
       --export=ALL,MODE=eval,BATCH=batch3/$name,EXPECT_STEPS=1000000 $S 2>/dev/null)
  echo "$(date -Is) $name tests: $id" | tee -a $LOG
}
for f in $ORDER; do
  pick fa_only_$f && submit fa_only_$f "$FAST ${FX[$f]}"
  rest=""; for g in $ORDER; do [ "$g" != "$f" ] && rest="$rest ${FX[$g]}"; done
  pick fa_no_$f && submit fa_no_$f "$FAST$rest"
done
true
