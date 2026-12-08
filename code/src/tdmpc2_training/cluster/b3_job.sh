#!/bin/bash
# Batch 3 jobs on Narval: train one seed per array task, or test it.
#
# MODE=train (default): train CONFIG to STEPS (resuming from the run's last
#   checkpoint, so a 1M run is two 500k pieces chained with --dependency).
# MODE=eval: task_eval.py --all on the run (final tests, disturbances,
#   snapshots and the reward per step). For Batch 2 runs (RUN_ROOT pointing at
#   an existing batch) the results go to *_b3 folders.
#
# Submit from $SCRATCH (logs land there), e.g. H3a, seeds 0-2:
#   cd $SCRATCH
#   S=~/multi-agentCrazyflieLift/code/src/tdmpc2_training/cluster/b3_job.sh
#   A=$(sbatch --parsable --array=0-2 --export=ALL,CONFIG=config_b3_dr_lag,BATCH=batch3/dr_lag,STEPS=500000 $S)
#   B=$(sbatch --parsable --array=0-2 --dependency=aftercorr:$A --export=ALL,CONFIG=config_b3_dr_lag,BATCH=batch3/dr_lag,STEPS=1000000 $S)
#   sbatch --array=0-2 --time=2:00:00 --dependency=aftercorr:$B --export=ALL,MODE=eval,BATCH=batch3/dr_lag $S
# Extra Hydra settings in EXTRA, e.g. EXTRA="env.task.smooth_weight=0.003".
#SBATCH --account=def-cbelling-ab
#SBATCH --gres=gpu:a100_2g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=3:00:00
#SBATCH --job-name=tdmpc2-b3
#SBATCH --output=%x-%A_%a.out
set -e

MODE=${MODE:-train}
CONFIG=${CONFIG:-}
BATCH=${BATCH:?set BATCH, e.g. batch3/dr_lag}
STEPS=${STEPS:-1000000}
EXTRA=${EXTRA:-}
SEED=$SLURM_ARRAY_TASK_ID
BATCH_DIR=$SCRATCH/tdmpc2/$BATCH
RUN_DIR=$BATCH_DIR/$(printf "seed_%02d" "$SEED")

cd ~/multi-agentCrazyflieLift
SCRIPTS=code/src/tdmpc2_training
PY="bash $SCRIPTS/cluster/python.sh"
mkdir -p "$RUN_DIR"
echo "$MODE seed $SEED of $BATCH on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
nvidia-smi -L

if [ "$MODE" = "train" ]; then
  : "${CONFIG:?set CONFIG}"
  # Record what this batch ran: one entry per launch (each piece appends one).
  COMMIT=$(git rev-parse HEAD)
  DIRTY=$([ -n "$(git status --porcelain)" ] && echo true || echo false)
  echo "{\"seed\": $SEED, \"config\": \"$CONFIG\", \"extra\": \"$EXTRA\", \"steps\": $STEPS, \"commit\": \"$COMMIT\", \"uncommitted_changes\": $DIRTY, \"job\": \"${SLURM_ARRAY_JOB_ID}_${SEED}\", \"start\": \"$(date -Is)\"}" >> "$BATCH_DIR/launches.jsonl"
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total \
    --format=csv -l 30 >> "$RUN_DIR/gpu_usage.csv" 2>&1 &
  GPU_LOGGER=$!
  trap 'kill $GPU_LOGGER 2>/dev/null || true' EXIT
  if [ ! -d "$RUN_DIR/checkpoint/$STEPS" ]; then
    $PY $SCRIPTS/train_hover.py --config-name="$CONFIG" seed="$SEED" \
      max_steps="$STEPS" hydra.run.dir="$RUN_DIR" $EXTRA
  fi
  echo "seed $SEED trained to $STEPS steps, $(date)"
elif [ "$MODE" = "eval" ]; then
  # EXPECT_STEPS: refuse to test a run whose training did not finish.
  if [ -n "${EXPECT_STEPS:-}" ] && [ ! -d "$RUN_DIR/checkpoint/$EXPECT_STEPS" ]; then
    echo "seed $SEED: no checkpoint at $EXPECT_STEPS steps, not testing"; exit 1
  fi
  $PY $SCRIPTS/task_eval.py "$RUN_DIR" --all ${EVAL_ARGS:-}
  echo "seed $SEED tested, $(date)"
elif [ "$MODE" = "follow" ]; then
  # follow_eval.py (wave 9, Dec 8, 2026): still and moving targets under real-drone delays.
  if [ -n "${EXPECT_STEPS:-}" ] && [ ! -d "$RUN_DIR/checkpoint/$EXPECT_STEPS" ]; then
    echo "seed $SEED: no checkpoint at $EXPECT_STEPS steps, not testing"; exit 1
  fi
  $PY $SCRIPTS/follow_eval.py "$RUN_DIR" ${EVAL_ARGS:-}
  echo "seed $SEED follow-tested, $(date)"
elif [ "$MODE" = "stress" ]; then
  # stress_eval.py: harder conditions than task_eval (Nov 22, 2026), final snapshot.
  # STRESS_MODES: planner, plan64x2, policy (policy network alone = the laptop mode), comma separated.
  $PY $SCRIPTS/stress_eval.py "$RUN_DIR" --modes "${STRESS_MODES:-planner,plan64x2}" --set "${STRESS_SET:-stress}"
  echo "seed $SEED stress-tested, $(date)"
else
  echo "unknown MODE $MODE"; exit 1
fi
