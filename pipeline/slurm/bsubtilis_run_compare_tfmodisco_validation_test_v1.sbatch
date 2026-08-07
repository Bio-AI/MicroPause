#!/usr/bin/env bash
#SBATCH --job-name=bsub_tfm_cmp
#SBATCH --time=01:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_tfm_cmp_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_tfm_cmp_%j.err

set -eo pipefail

ROOT=/data/szhao_data/03_Bacterial/species/bsubtilis
SCRIPT=${ROOT}/scripts/bsubtilis_compare_tfmodisco_validation_test_v1.py
MODEL_ROOT=${ROOT}/results/model_cnn/seqonly201_strict500_seed42_v1
VALIDATION_DIR=${MODEL_ROOT}/tfmodisco_validation_discovery_v1
TEST_DIR=${MODEL_ROOT}/tfmodisco_test_confirmation_v1
FINAL_DIR=${MODEL_ROOT}/tfmodisco_validation_test_comparison_v1
WORK_DIR=${MODEL_ROOT}/tfmodisco_validation_test_comparison_v1.work
ENV_PREFIX=/data/szhao_data/software/miniconda3/envs/tfmodisco
COMPLETE_MARKER=${ENV_PREFIX}/.codex_modisco_2.5.2_complete
CACHE_ROOT=/data/szhao_data/software/cache_codex_tfmodisco

test -f "${SCRIPT}"
test ! -L "${SCRIPT}"
test -d "${VALIDATION_DIR}"
test ! -L "${VALIDATION_DIR}"
test -d "${TEST_DIR}"
test ! -L "${TEST_DIR}"
test "$(cat "${VALIDATION_DIR}/TFMODISCO_VALIDATION_DISCOVERY_COMPLETE")" = PASS
test "$(cat "${TEST_DIR}/TFMODISCO_TEST_CONFIRMATION_COMPLETE")" = PASS
test -f "${COMPLETE_MARKER}"
test ! -e "${FINAL_DIR}"
test ! -e "${WORK_DIR}"

export PYTHONHASHSEED=42
export PYTHONNOUSERSITE=1
export XDG_CACHE_HOME=${CACHE_ROOT}/xdg
export NUMBA_CACHE_DIR=${CACHE_ROOT}/numba
export MPLCONFIGDIR=${CACHE_ROOT}/matplotlib
export TMPDIR=${CACHE_ROOT}/tmp
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK}

mkdir -p "${XDG_CACHE_HOME}" "${NUMBA_CACHE_DIR}" "${MPLCONFIGDIR}" "${TMPDIR}"
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PREFIX}"
set -u

echo "Starting B. subtilis validation-test TF-MoDISco comparison: $(date)"
echo "host: $(hostname)"
echo "slurm_job_id: ${SLURM_JOB_ID}"

python -u "${SCRIPT}" \
  --validation-dir "${VALIDATION_DIR}" \
  --test-dir "${TEST_DIR}" \
  --workdir "${WORK_DIR}" \
  --final-outdir "${FINAL_DIR}" \
  --slurm-job-id "${SLURM_JOB_ID}"

echo "Finished B. subtilis validation-test TF-MoDISco comparison: $(date)"
