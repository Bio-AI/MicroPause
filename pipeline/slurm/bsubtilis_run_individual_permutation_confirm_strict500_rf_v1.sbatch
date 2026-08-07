#!/usr/bin/env bash
#SBATCH --job-name=bsub_rf_indiv_confirm
#SBATCH --partition=bio
#SBATCH --time=04:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=4
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_rf_indiv_confirm_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_rf_indiv_confirm_%j.err

set -eo pipefail

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python /data/szhao_data/03_Bacterial/species/bsubtilis/scripts/bsubtilis_individual_permutation_strict500_rf_v1.py \
  confirm \
  --n-chunks 16
