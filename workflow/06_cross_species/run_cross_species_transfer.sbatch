#!/usr/bin/env bash
# Formal bidirectional zero-shot transfer: frozen source models -> target Test only.

#SBATCH --job-name=pause_transfer
#SBATCH --partition=bio
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --output=/home/szhao/log/codex_jobs/pause_transfer_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/pause_transfer_%j.err

set -eo pipefail

source /data/szhao_data/03_xijun/03_workflow/config/project_paths.sh
SCRIPT_ROOT="${WORKFLOW_ROOT}/04_cross_species"
SCRIPT="${SCRIPT_ROOT}/predict_transfer.py"
RESULT_PARENT="${CROSS_SPECIES_RESULTS_ROOT}"
FINAL_DIR="${RESULT_PARENT}/rf_lr_cnn_target_test"
WORK_DIR="${FINAL_DIR}.work_${SLURM_JOB_ID:-manual}"
SOURCE_MANIFEST="${WORK_DIR}.source_code.sha256"

cleanup_source_manifest() {
    [[ -z "${SOURCE_MANIFEST:-}" ]] || rm -f -- "${SOURCE_MANIFEST}"
}
trap cleanup_source_manifest EXIT

for path in "${SCRIPT}" "${WORKFLOW_ROOT}/config/project_paths.sh" \
    "${WORKFLOW_ROOT}/03_models/02_train_models/model_data.py" \
    "${WORKFLOW_ROOT}/03_models/02_train_models/train_cnn.py"; do
    [[ -s "${path}" && ! -L "${path}" ]] || { echo "ERROR: missing or invalid source file: ${path}" >&2; exit 1; }
done
case "${FINAL_DIR}" in "${CROSS_SPECIES_RESULTS_ROOT}"/*) ;; *) echo "ERROR: unsafe output path" >&2; exit 1 ;; esac
[[ ! -e "${FINAL_DIR}" && ! -e "${WORK_DIR}" && ! -e "${SOURCE_MANIFEST}" ]] || { echo "ERROR: refusing to overwrite output" >&2; exit 1; }

mkdir -p /home/szhao/log/codex_jobs "${RESULT_PARENT}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai
set -u

python --version
python -c 'import joblib, numpy, pandas, sklearn, torch; print("numpy", numpy.__version__); print("pandas", pandas.__version__); print("sklearn", sklearn.__version__); print("torch", torch.__version__)'
echo "Start: $(date --iso-8601=seconds)"
{
    echo "# SHA256 source manifest; captured before cross-species execution"
    echo "# Paths are relative to /data/szhao_data/03_xijun"
    sha256sum \
        "${SCRIPT}" \
        "${SCRIPT_ROOT}/run_cross_species_transfer.sbatch" \
        "${WORKFLOW_ROOT}/config/project_paths.sh" \
        "${WORKFLOW_ROOT}/03_models/02_train_models/model_data.py" \
        "${WORKFLOW_ROOT}/03_models/02_train_models/train_cnn.py"
} > "${SOURCE_MANIFEST}"

python "${SCRIPT}" --project-root "${PROJECT_ROOT}" --work-dir "${WORK_DIR}"
[[ "$(cat "${WORK_DIR}/RESULT_COMPLETE")" == "PASS" ]] || { echo "ERROR: result marker missing" >&2; exit 1; }
mv "${SOURCE_MANIFEST}" "${WORK_DIR}/source_code.sha256"
SOURCE_MANIFEST=""
mv "${WORK_DIR}" "${FINAL_DIR}"
echo "Output: ${FINAL_DIR}"
echo "Finish: $(date --iso-8601=seconds)"
