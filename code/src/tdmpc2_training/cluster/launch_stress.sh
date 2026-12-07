#!/bin/bash
# Stress tests (stress_eval.py) on the final snapshot of every seed of the given
# Batch 3 folders (default: wave 3 decay arm, all wave 4 and wave 5 arms).
#   bash .../cluster/launch_stress.sh [folders...]
#   STRESS_MODES=policy bash .../cluster/launch_stress.sh w6_combo_nofix   (laptop mode only)
set -e
S=~/multi-agentCrazyflieLift/code/src/tdmpc2_training/cluster/b3_job.sh
cd $SCRATCH
LOG=$SCRATCH/tdmpc2/batch3/job_ids.txt
B=$SCRATCH/tdmpc2/batch3
DIRS="$*"
[ -z "$DIRS" ] && DIRS="w3_w256_dr_fix_decay $(cd $B && ls -d w4_* w5_* | tr '\n' ' ')"
for d in $DIRS; do
  seeds=$(cd $B/$d && ls -d seed_* | sed 's/seed_0*//; s/^$/0/' | sort -n | tr '\n' ',' | sed 's/,$//')
  id=$(sbatch --parsable --array=$seeds --time=1:30:00 --job-name=b3-$d-stress \
       --export=ALL,MODE=stress,STRESS_MODES=${STRESS_MODES:-planner,plan64x2},BATCH=batch3/$d $S 2>/dev/null)
  echo "$(date -Is) $d stress tests: $id (seeds $seeds)" | tee -a $LOG
done
