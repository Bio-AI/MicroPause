#!/bin/bash
#SBATCH --job-name=bsub_crosspred_v1
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_crosspred_v1_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_crosspred_v1_%j.err

set -eo pipefail

BASE=/data/szhao_data/03_Bacterial/species/bsubtilis
SCRIPT="${BASE}/scripts/bsubtilis_cross_species_prediction_rf_lr_cnn_strict500_v1.py"
RESULT_PARENT="${BASE}/results/cross_species_prediction"
RESULT_FINAL="${RESULT_PARENT}/rf_lr_cnn_strict500_frozen_v1"
RESULT_WORK="${RESULT_FINAL}.work_${SLURM_JOB_ID}"

test -f "${SCRIPT}"
test ! -L "${SCRIPT}"
test ! -e "${RESULT_WORK}"
test ! -e "${RESULT_FINAL}"
mkdir -p "${RESULT_PARENT}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

python -u "${SCRIPT}" --work-dir "${RESULT_WORK}"

test -f "${RESULT_WORK}/RESULT_COMPLETE"
grep -qx 'PASS' "${RESULT_WORK}/RESULT_COMPLETE"
mv "${RESULT_WORK}" "${RESULT_FINAL}"

echo "FINAL_RESULT=${RESULT_FINAL}"
