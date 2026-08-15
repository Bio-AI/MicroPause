#!/usr/bin/env bash
# Summarize 24 completed RF feature-set transfer tasks with target-block bootstrap.

#SBATCH --job-name=pause_feature_summary
#SBATCH --partition=bio
#SBATCH --time=02:00:00
#SBATCH --mem=12G
#SBATCH --cpus-per-task=2
#SBATCH --output=/home/szhao/log/codex_jobs/pause_feature_summary_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/pause_feature_summary_%j.err

set -eo pipefail
source /data/szhao_data/03_xijun/03_workflow/config/project_paths.sh
SCRIPT_ROOT="${WORKFLOW_ROOT}/04_cross_species"
SCRIPT="${SCRIPT_ROOT}/summarize_feature_set_transfer_rf.py"
INPUT_ROOT="${CROSS_SPECIES_RESULTS_ROOT}/rf_feature_sets_target_test"
FINAL_DIR="${INPUT_ROOT}/summary"
WORK_DIR="${INPUT_ROOT}/.summary.work_${SLURM_JOB_ID:-manual}"
SOURCE_MANIFEST="${WORK_DIR}.source_code.sha256"

cleanup_source_manifest() { [[ -z "${SOURCE_MANIFEST:-}" ]] || rm -f -- "${SOURCE_MANIFEST}"; }
trap cleanup_source_manifest EXIT
[[ -s "${SCRIPT}" && ! -L "${SCRIPT}" ]] || { echo "ERROR: invalid script ${SCRIPT}" >&2; exit 1; }
[[ -d "${INPUT_ROOT}" && ! -L "${INPUT_ROOT}" ]] || { echo "ERROR: invalid input root" >&2; exit 1; }
[[ ! -e "${FINAL_DIR}" && ! -e "${WORK_DIR}" && ! -e "${SOURCE_MANIFEST}" ]] || { echo "ERROR: refusing to overwrite summary output" >&2; exit 1; }

mkdir -p /home/szhao/log/codex_jobs
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai
set -u
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
echo "Start: $(date --iso-8601=seconds)"
python --version
python -c 'import numpy, pandas, sklearn; print("numpy", numpy.__version__); print("pandas", pandas.__version__); print("sklearn", sklearn.__version__)'
{
    echo "# SHA256 source manifest; captured before RF feature-set summary"
    sha256sum "${SCRIPT}" "${SCRIPT_ROOT}/run_summarize_feature_set_transfer_rf.sbatch" "${WORKFLOW_ROOT}/config/project_paths.sh"
} > "${SOURCE_MANIFEST}"
python "${SCRIPT}" --input-root "${INPUT_ROOT}" --work-dir "${WORK_DIR}"
[[ "$(cat "${WORK_DIR}/RESULT_COMPLETE")" == "PASS" ]] || { echo "ERROR: completion marker missing" >&2; exit 1; }
mv "${SOURCE_MANIFEST}" "${WORK_DIR}/source_code.sha256"
SOURCE_MANIFEST=""
mv "${WORK_DIR}" "${FINAL_DIR}"
echo "Output: ${FINAL_DIR}"
echo "Finish: $(date --iso-8601=seconds)"
