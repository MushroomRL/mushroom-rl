#!/bin/bash
#SBATCH --job-name=paolo_iiwa_sac
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=48:00:00
#SBATCH --array=0-14
#SBATCH --output=slurm_%A_%a.out
#SBATCH --error=slurm_%A_%a.err
# Job array: one job = one seed (0..14), one core each. Submit with: sbatch mushroom_rl/environments/mujoco_envs/air_hockey/paolo_iiwa/run_sac_iiwa.slurm

module load Miniforge3/25.3.0-3
eval "$(conda shell.bash hook)"
conda activate paolo

SEED=$SLURM_ARRAY_TASK_ID

cd "$SLURM_SUBMIT_DIR"
python mushroom_rl/environments/mujoco_envs/air_hockey/paolo_iiwa/air_hockey_paolo_iiwa_sac.py --no-render --seed $SEED
