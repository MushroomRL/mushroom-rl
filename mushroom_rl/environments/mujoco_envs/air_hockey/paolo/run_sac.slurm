#!/bin/bash
#SBATCH --job-name=paolo_sac
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=slurm_%j.out
#SBATCH --error=slurm_%j.err
# Manual version: one job = one seed (SEED below). Submit with: sbatch run_sac.slurm
# Later, to run 15 seeds as a job array: replace SEED=0 with SEED=$SLURM_ARRAY_TASK_ID and add
#   #SBATCH --array=0-14
# (then the output files need %A_%a instead of %j).

# TODO (cluster specific, fill in): activate the python environment that has mushroom_rl installed
# source ~/venvs/paolo/bin/activate

SEED=0

cd "$SLURM_SUBMIT_DIR"
python mushroom_rl/environments/mujoco_envs/air_hockey/paolo/air_hockey_paolo_sac_2.py --no-render --seed $SEED
