#!/bin/bash
# Final tests and disturbance tests of each run at its validation-chosen
# snapshot (the snapshot with the best success on the 40 validation starts,
# ties to the later one). One line "run_dir step" per array task in RUNS_FILE
# (made by analyze_batch3-style selection; see outputs/batch3/best_snapshots.txt).
#   sbatch --array=0-N --export=ALL,RUNS_FILE=... b3_best_job.sh
#SBATCH --account=def-cbelling-ab
#SBATCH --gres=gpu:a100_2g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --job-name=b3-best
#SBATCH --output=%x-%A_%a.out
set -e
read RUN_DIR STEP <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$RUNS_FILE")"
cd ~/multi-agentCrazyflieLift
echo "best snapshot $STEP of $RUN_DIR on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
bash code/src/tdmpc2_training/cluster/python.sh code/src/tdmpc2_training/task_eval.py "$RUN_DIR" \
  --final --disturbances --snapshot "$STEP" --suffix _best
echo "done, $(date)"
