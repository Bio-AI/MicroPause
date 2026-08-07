#!/bin/bash
#SBATCH --job-name=ecoli_cnn201_s42
#SBATCH --time=12:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --output=/home/szhao/log/codex_jobs/ecoli_cnn201_s42_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/ecoli_cnn201_s42_%j.err

set -eo pipefail

cd /data/szhao_data/03_Bacterial

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

python -u scripts/codex_train_cnn201_strict500_frozen_seed42_v1.py
