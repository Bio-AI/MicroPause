#!/bin/bash
#SBATCH --job-name=ecoli_lr_full
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=/home/szhao/log/codex_jobs/ecoli_lr_full_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/ecoli_lr_full_%j.err

set -eo pipefail

cd /data/szhao_data/03_Bacterial

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

python -u scripts/codex_train_full_feature_l2_lr_strict500_seed42_v1.py
