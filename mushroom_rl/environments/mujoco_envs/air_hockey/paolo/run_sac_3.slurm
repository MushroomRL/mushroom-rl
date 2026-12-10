#!/bin/bash
#SBATCH --job-name=paolo_sac3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=30:00:00
#SBATCH --array=0-14
#SBATCH --output=slurm_%A_%a.out
#SBATCH --error=slurm_%A_%a.err
# Job array: one job = one seed (0..14), one core each. Submit with: sbatch run_sac_3.slurm

module load Miniforge3/25.3.0-3
eval "$(conda shell.bash hook)"
conda activate paolo

SEED=$SLURM_ARRAY_TASK_ID

cd "$SLURM_SUBMIT_DIR"
python mushroom_rl/environments/mujoco_envs/air_hockey/paolo/air_hockey_paolo_sac_3.py --no-render --seed $SEED
