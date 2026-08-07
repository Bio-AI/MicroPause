#!/usr/bin/env bash
#SBATCH --job-name=bact_size_sum
#SBATCH --partition=bio
#SBATCH --time=04:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --output=/home/szhao/log/codex_jobs/bact_size_sum_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bact_size_sum_%j.err

set -eo pipefail

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python /data/szhao_data/03_Bacterial/species/bsubtilis/scripts/bsubtilis_summarize_ecoli_train_size_matched_transfer_v1.py
