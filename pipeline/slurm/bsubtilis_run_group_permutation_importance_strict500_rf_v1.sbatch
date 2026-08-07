#!/bin/bash
#SBATCH --job-name=bsub_rf_groupperm
#SBATCH --time=06:00:00
#SBATCH --mem=40G
#SBATCH --cpus-per-task=8
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_rf_groupperm_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_rf_groupperm_%j.err

set -eo pipefail

BASE=/data/szhao_data/03_Bacterial/species/bsubtilis
SCRIPT="${BASE}/scripts/bsubtilis_group_permutation_importance_strict500_rf_v1.py"
FINAL="${BASE}/results/model_rf/full_feature_rf_v2_dnashape_strict500_seed42_v1/permutation_importance_group_seed42_v1"
WORK="${FINAL}.work_${SLURM_JOB_ID}"

test -f "${SCRIPT}"
test ! -L "${SCRIPT}"
test ! -e "${WORK}"
test ! -e "${FINAL}"

export PYTHONHASHSEED=42
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

python -u "${SCRIPT}" \
  --workdir "${WORK}" \
  --final-outdir "${FINAL}"
