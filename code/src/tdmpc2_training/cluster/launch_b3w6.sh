#!/bin/bash
# Batch 3, wave 6 (Nov 22, 2026). Wave 4-5 finding: rate-command models pass
# ~100 % of the standard tests, but hover 1.2-2 cm off the target while the
# cascaded PID holds 0.3 cm; the lab's reward barely separates 1.4 from 0.3 cm.
# Wave 6a: a precision bonus w * exp(-d / scale) (hover_task precision_weight /
# precision_scale), one change from w4_rate_idr, seeds 0-4:
#   w6_prec1      w 0.01, scale 3 cm
#   w6_prec3      w 0.03, scale 3 cm
#   w6_prec1_s1   w 0.01, scale 1 cm (sharper)
# Wave 6b (final recipe, seeds 0-9), chosen from the stress tests (analyze_stress.py,
# 06:45): one-change arms that raised the stress score vs w4_rate_idr with a
# bootstrap interval above zero were width 512 (+10), 32 drones (+9), wind 0-3 (+9),
# no fixes (+8), wider DR (+8), rates +-1 (+7, but wind 4-5 m/s fall), utd 2
# (+6, 1.7x slower), temperature 0.5 (+6). Combined:
#   w6_combo        rate + inner-loop DR + wider DR (mass 0.85-1.15, motor 0.9-1.1,
#                   lag 0-2) + wind 0-3 + width 512 + 32 drones + temperature 0.5
#                   + fixes + LR decay
#   w6_combo_nofix  the same without the TD-MPC2 fixes
#   bash .../cluster/launch_b3w6.sh [names...]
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
  id=$(sbatch --parsable --array=$seeds --job-name=b3-$name-stress --time=1:30:00 --dependency=afterany:$id \
       --export=ALL,MODE=stress,BATCH=batch3/$name $S 2>/dev/null)
  echo "$(date -Is) $name stress tests: $id" | tee -a $LOG
}
ALL_ARGS="$*"
pick() { [ -z "$ALL_ARGS" ] || [[ " $ALL_ARGS " == *" $1 "* ]]; }
Q=${SEEDS:-0-4}; RI=config_b3_rate_idr; P="500000 1000000"
pick w6_prec1    && submit_run w6_prec1    $Q $RI "$BASE +env.task.precision_weight=0.01 +env.task.precision_scale=0.03" $P
pick w6_prec3    && submit_run w6_prec3    $Q $RI "$BASE +env.task.precision_weight=0.03 +env.task.precision_scale=0.03" $P
pick w6_prec1_s1 && submit_run w6_prec1_s1 $Q $RI "$BASE +env.task.precision_weight=0.01 +env.task.precision_scale=0.01" $P
COMBO="encoder.encoder_dim=512 world_model.latent_dim=512 env.num_envs=32 env.utd_ratio=1.0 seed_steps=512 env.task.wind_max=3.0 tdmpc2.temperature=0.5 $DECAY"
C=${SEEDS:-0-9}
pick w6_combo       && submit_run w6_combo       $C ${RI}_drwide "$COMBO $FIX" $P
pick w6_combo_nofix && submit_run w6_combo_nofix $C ${RI}_drwide "$COMBO" $P
true
