#!/usr/bin/env bash
#SBATCH --job-name=bsub_rf_indiv_screen
#SBATCH --partition=bio
#SBATCH --array=0-15%4
#SBATCH --time=08:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=4
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_rf_indiv_screen_%A_%a.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_rf_indiv_screen_%A_%a.err

set -eo pipefail

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python /data/szhao_data/03_Bacterial/species/bsubtilis/scripts/bsubtilis_individual_permutation_strict500_rf_v1.py \
  screen \
  --chunk-id "${SLURM_ARRAY_TASK_ID}" \
  --n-chunks 16
