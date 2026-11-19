#!/bin/bash
# Is the vendored TD-MPC2 (tdmpc2_jax/, ShaneFlandermeyer/tdmpc2-jax @ 5b05ff4)
# a faithful TD-MPC2? Train it on DeepMind Control tasks with published
# TD-MPC2 learning curves (nicklashansen/tdmpc2, results/tdmpc2/*.csv) and
# compare. Published-size settings (config.yaml) except one environment, as in
# every drone run. Separate Python env with dm_control (~/envs/tdmpc2-dmc),
# so the drone environment is untouched.
#   sbatch --array=0-1 --export=ALL,TASK=walker-walk dmc_bench_job.sh
#SBATCH --account=def-cbelling-ab
#SBATCH --gres=gpu:a100_2g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=7:00:00
#SBATCH --job-name=b3-dmc
#SBATCH --output=%x-%A_%a.out
set -e
TASK=${TASK:?set TASK, e.g. walker-walk}
NAME=${NAME:-unfixed}      # folder name for this variant
EXTRA=${EXTRA:-}           # extra Hydra settings, e.g. the TD-MPC2 fixes
STEPS=${STEPS:-500000}
SEED=$SLURM_ARRAY_TASK_ID
RUN_DIR=$SCRATCH/tdmpc2/batch3/dmc_bench/$NAME/$TASK/seed_$(printf %02d $SEED)
mkdir -p "$RUN_DIR"
cd ~/multi-agentCrazyflieLift/code/src/tdmpc2_training
echo "DMC benchmark $NAME $TASK seed $SEED on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
module load apptainer
export MUJOCO_GL=off   # state observations only: no rendering (EGL is unavailable in the container)
apptainer exec --nv --cleanenv --env MUJOCO_GL=off ~/containers/python311.sif ~/envs/tdmpc2-dmc/bin/python -m tdmpc2_jax.train \
  env.backend=dmc env.env_id=$TASK env.num_envs=1 env.asynchronous=False \
  seed=$SEED max_steps=$STEPS buffer_size=$STEPS save_interval_steps=100000 log_interval_steps=5000 \
  hydra.run.dir="$RUN_DIR" $EXTRA
echo "done $(date)"
