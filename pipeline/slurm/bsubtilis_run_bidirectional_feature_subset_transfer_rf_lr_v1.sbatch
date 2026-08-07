#!/usr/bin/env bash
#SBATCH --job-name=bact_feat_transfer
#SBATCH --partition=bio
#SBATCH --array=0-7%2
#SBATCH --time=08:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=/home/szhao/log/codex_jobs/bact_feat_transfer_%A_%a.out
#SBATCH --error=/home/szhao/log/codex_jobs/bact_feat_transfer_%A_%a.err

set -eo pipefail

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python /data/szhao_data/03_Bacterial/species/bsubtilis/scripts/bsubtilis_bidirectional_feature_subset_transfer_rf_lr_v1.py \
  --task-id "${SLURM_ARRAY_TASK_ID}"
