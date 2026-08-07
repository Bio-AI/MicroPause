#!/bin/bash
#SBATCH --job-name=bact_grp_xfer
#SBATCH --partition=bio
#SBATCH --time=08:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-25%2
#SBATCH --output=/home/szhao/log/codex_jobs/bact_grp_xfer_%A_%a.out
#SBATCH --error=/home/szhao/log/codex_jobs/bact_grp_xfer_%A_%a.err

set -eo pipefail
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python /data/szhao_data/03_Bacterial/species/bsubtilis/scripts/bacterial_bidirectional_feature_group_transfer_rf_lr_v2.py \
  --task-id "${SLURM_ARRAY_TASK_ID}"
