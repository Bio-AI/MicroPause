#!/usr/bin/env bash
#SBATCH --job-name=bact_gperm_sum
#SBATCH --partition=bio
#SBATCH --time=01:00:00
#SBATCH --mem=2G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/bact_gperm_sum_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bact_gperm_sum_%j.err

set -eo pipefail

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

ROOT=/data/szhao_data/03_Bacterial/species/bsubtilis/results/cross_species_feature_transfer/group_permutation_rf_lr_full_models_v1
FINAL="${ROOT}/summary_v1"
WORK="${FINAL}.work_${SLURM_JOB_ID}"

python /data/szhao_data/03_Bacterial/species/bsubtilis/scripts/bsubtilis_summarize_cross_species_group_permutation_rf_lr_v1.py \
  --workdir "${WORK}" \
  --final-outdir "${FINAL}"
