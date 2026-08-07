#!/usr/bin/env bash
#SBATCH --job-name=bsub_tfm_posv2
#SBATCH --time=00:30:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_tfm_posv2_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_tfm_posv2_%j.err

set -eo pipefail

ROOT=/data/szhao_data/03_Bacterial/species/bsubtilis
SCRIPT=${ROOT}/scripts/bsubtilis_tfmodisco_position_sensitivity_v2.py
MODEL_ROOT=${ROOT}/results/model_cnn/seqonly201_strict500_seed42_v1
FINAL_DIR=${MODEL_ROOT}/tfmodisco_validation_test_position_sensitivity_v2
WORK_DIR=${MODEL_ROOT}/tfmodisco_validation_test_position_sensitivity_v2.work
ENV_PREFIX=/data/szhao_data/software/miniconda3/envs/tfmodisco

test -f "${SCRIPT}"
test ! -L "${SCRIPT}"
test ! -e "${FINAL_DIR}"
test ! -e "${WORK_DIR}"

export PYTHONHASHSEED=42
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK}

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PREFIX}"
set -u

echo "Starting TF-MoDISco position sensitivity v2: $(date)"
echo "host: $(hostname)"
echo "slurm_job_id: ${SLURM_JOB_ID}"

python -u "${SCRIPT}" \
  --workdir "${WORK_DIR}" \
  --final-outdir "${FINAL_DIR}" \
  --slurm-job-id "${SLURM_JOB_ID}"

echo "Finished TF-MoDISco position sensitivity v2: $(date)"
