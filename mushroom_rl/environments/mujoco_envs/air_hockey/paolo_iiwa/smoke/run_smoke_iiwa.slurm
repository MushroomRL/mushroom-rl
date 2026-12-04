#!/bin/bash
#SBATCH --job-name=paolo_iiwa_smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --array=0-1
#SBATCH --output=slurm_smoke_%A_%a.out
#SBATCH --error=slurm_smoke_%A_%a.err
# Job array: SMOKE TEST, 2 jobs = seeds 0 and 1, one core each. Submit with: sbatch mushroom_rl/environments/mujoco_envs/air_hockey/paolo_iiwa/smoke/run_smoke_iiwa.slurm

module load Miniforge3/25.3.0-3
eval "$(conda shell.bash hook)"
conda activate paolo

SEED=$SLURM_ARRAY_TASK_ID

cd "$SLURM_SUBMIT_DIR"
python mushroom_rl/environments/mujoco_envs/air_hockey/paolo_iiwa/smoke/air_hockey_paolo_iiwa_sac_smoke.py --no-render --seed $SEED
ls -R sac_results_smoke_iiwa/seed_$SEED | head -30
