#!/usr/bin/env bash
#SBATCH --job-name=bsub_rf_grpabl
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_rf_grpabl_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_rf_grpabl_%j.err

set -euo pipefail

ROOT="/data/szhao_data/03_Bacterial/species/bsubtilis"
SCRIPT="${ROOT}/scripts/bsubtilis_rf_group_leave_one_out_ablation_strict500_seed42_v1.py"
PARENT="${ROOT}/results/model_rf/full_feature_rf_v2_dnashape_strict500_seed42_v1"
FINAL="${PARENT}/group_leave_one_out_ablation_seed42_v1"
WORK="${PARENT}/group_leave_one_out_ablation_seed42_v1.work_${SLURM_JOB_ID}"
PYTHON="/data/szhao_data/software/miniconda3/envs/ai/bin/python"

test -f "${SCRIPT}"
test ! -L "${SCRIPT}"
test -d "${PARENT}"
test ! -L "${PARENT}"
test ! -e "${FINAL}"
test ! -e "${WORK}"
mkdir -p /home/szhao/log/codex_jobs

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

"${PYTHON}" "${SCRIPT}" \
  --output-dir "${FINAL}" \
  --work-dir "${WORK}" \
  --n-jobs "${SLURM_CPUS_PER_TASK}"
