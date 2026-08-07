#!/bin/bash
#SBATCH --job-name=ecoli_cnn201_ms
#SBATCH --array=1-2
#SBATCH --time=12:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --output=/home/szhao/log/codex_jobs/ecoli_cnn201_ms_%A_%a.out
#SBATCH --error=/home/szhao/log/codex_jobs/ecoli_cnn201_ms_%A_%a.err

set -eo pipefail

cd /data/szhao_data/03_Bacterial

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export CNN_MODEL_SEED="${SLURM_ARRAY_TASK_ID}"

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

python -u scripts/codex_train_cnn201_strict500_seed1_2_v1.py
