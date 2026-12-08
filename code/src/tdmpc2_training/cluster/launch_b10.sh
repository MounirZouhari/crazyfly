#!/bin/bash
# Batch 3, wave 10 (Dec 8, 2026): fast moving targets. Wave 9's follow model swung wide on 1 m/s
# curves (12 cm outside a 1 m/s circle at the real delay) because its practice targets were faster
# than 0.8 m/s only 0.6 % of the time (diag_follow.py). Both arms = w9_follow_lag4 (lag 0-4, motor
# lag 10-100 ms, medium recipe) with practice targets that really move fast ("mix": random waves,
# constant-speed circles and back-and-forth lines, 0.1-1.3 m/s):
#   w10_mix       mix only                    (does practice alone fix it?)
#   w10_mix_acc   mix + target acceleration   (does a feed-forward cue for curves help on top?)
# 11 seeds each; then follow_eval (now with a never-trained figure eight), task_eval, stress, real stress.
# References re-run follow_eval (same seeds, so old motions reproduce; adds the figure eight):
# w9_follow_lag4 and w9_lag4, seeds 0-10.
#   bash .../cluster/launch_b10.sh [names...]
set -e
S=~/multi-agentCrazyflieLift/code/src/tdmpc2_training/cluster/b3_job.sh
cd $SCRATCH
LOG=$SCRATCH/tdmpc2/batch3/job_ids.txt
FAST="encoder.encoder_dim=256 world_model.latent_dim=256 env.num_envs=16 env.utd_ratio=1.0 seed_steps=512"
DECAY="world_model.lr_decay=True world_model.lr_decay_total_steps=1000000"
TIME=${TIME:-3:00:00}
SEEDS=${SEEDS:-0-10}

test_env() {
  if [ "$1" = realstress ]; then echo "MODE=stress,STRESS_SET=real,STRESS_MODES=plan64x2"; else echo "MODE=$1"; fi
}
submit_run() {   # name config
  local name=$1 config=$2 dep="" id
  for steps in 500000 1000000; do
    id=$(sbatch --parsable --array=$SEEDS --time=$TIME --job-name=b10-$name $dep \
         --export=ALL,MODE=train,CONFIG=$config,BATCH=batch3/$name,STEPS=$steps,EXTRA="$FAST $DECAY" $S)
    echo "$(date -Is) $name train to $steps: $id (seeds $SEEDS, config $config, extra '$FAST $DECAY')" | tee -a $LOG
    dep="--dependency=aftercorr:$id"
  done
  for mode in follow eval stress realstress; do
    id2=$(sbatch --parsable --array=$SEEDS --job-name=b10-$name-$mode --time=3:00:00 $dep \
          --export=ALL,$(test_env $mode),BATCH=batch3/$name,EXPECT_STEPS=1000000 $S)
    echo "$(date -Is) $name $mode tests: $id2" | tee -a $LOG
  done
}
reference() {   # existing run: follow_eval again with the new motions
  local name=$1 id
  id=$(sbatch --parsable --array=0-10 --job-name=b10-ref-$name-follow --time=3:00:00 \
       --export=ALL,MODE=follow,EVAL_ARGS=--overwrite,BATCH=batch3/$name,EXPECT_STEPS=1000000 $S)
  echo "$(date -Is) reference $name follow tests (with figure eight): $id" | tee -a $LOG
}
ALL_ARGS="$*"
pick() { [ -z "$ALL_ARGS" ] || [[ " $ALL_ARGS " == *" $1 "* ]]; }

pick w10_mix     && submit_run w10_mix     config_b10_mix
pick w10_mix_acc && submit_run w10_mix_acc config_b10_mix_acc
pick ref         && reference w9_follow_lag4 && reference w9_lag4
true
