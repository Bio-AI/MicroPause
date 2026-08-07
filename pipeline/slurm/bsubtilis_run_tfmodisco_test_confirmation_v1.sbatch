#!/usr/bin/env bash
#SBATCH --job-name=bsub_tfm_test
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_tfm_test_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_tfm_test_%j.err

set -eo pipefail

ROOT=/data/szhao_data/03_Bacterial/species/bsubtilis
SCRIPT=${ROOT}/scripts/bsubtilis_tfmodisco_test_confirmation_v1.py
INPUT_DIR=${ROOT}/results/model_cnn/seqonly201_strict500_seed42_v1/deepshap_formal_val_test_v1/tfmodisco_inputs_hypothetical_v1
VALIDATION_DIR=${ROOT}/results/model_cnn/seqonly201_strict500_seed42_v1/tfmodisco_validation_discovery_v1
FINAL_DIR=${ROOT}/results/model_cnn/seqonly201_strict500_seed42_v1/tfmodisco_test_confirmation_v1
WORK_DIR=${ROOT}/results/model_cnn/seqonly201_strict500_seed42_v1/tfmodisco_test_confirmation_v1.work
ENV_PREFIX=/data/szhao_data/software/miniconda3/envs/tfmodisco
COMPLETE_MARKER=${ENV_PREFIX}/.codex_modisco_2.5.2_complete
CACHE_ROOT=/data/szhao_data/software/cache_codex_tfmodisco

test -f "${SCRIPT}"
test ! -L "${SCRIPT}"
test -d "${INPUT_DIR}"
test ! -L "${INPUT_DIR}"
test -d "${VALIDATION_DIR}"
test ! -L "${VALIDATION_DIR}"
test -f "${VALIDATION_DIR}/TFMODISCO_VALIDATION_DISCOVERY_COMPLETE"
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

echo "Starting B. subtilis test TF-MoDISco: $(date)"
echo "host: $(hostname)"
echo "slurm_job_id: ${SLURM_JOB_ID}"
echo "modisco_version: $(python -c 'import importlib.metadata as m; print(m.version("modisco"))')"
echo "parameters: frozen exactly from B. subtilis validation"

python -u "${SCRIPT}" \
  --input-dir "${INPUT_DIR}" \
  --validation-dir "${VALIDATION_DIR}" \
  --workdir "${WORK_DIR}" \
  --final-outdir "${FINAL_DIR}" \
  --slurm-job-id "${SLURM_JOB_ID}"

echo "Finished B. subtilis test TF-MoDISco: $(date)"
