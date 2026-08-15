#!/usr/bin/env bash
# Test paired Full-minus-feature-set AUROC contrasts using existing block bootstraps.

#SBATCH --job-name=pause_feature_delta
#SBATCH --partition=bio
#SBATCH --time=00:30:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/pause_feature_delta_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/pause_feature_delta_%j.err

set -eo pipefail
source /data/szhao_data/03_xijun/03_workflow/config/project_paths.sh
SCRIPT_ROOT="${WORKFLOW_ROOT}/04_cross_species"
SCRIPT="${SCRIPT_ROOT}/summarize_feature_set_transfer_rf_differences.py"
SUMMARY_ROOT="${CROSS_SPECIES_RESULTS_ROOT}/rf_feature_sets_target_test/summary"
FINAL_DIR="${SUMMARY_ROOT}/paired_full_auroc"
WORK_DIR="${SUMMARY_ROOT}/.paired_full_auroc.work_${SLURM_JOB_ID:-manual}"
SOURCE_MANIFEST="${WORK_DIR}.source_code.sha256"

cleanup_source_manifest() { [[ -z "${SOURCE_MANIFEST:-}" ]] || rm -f -- "${SOURCE_MANIFEST}"; }
trap cleanup_source_manifest EXIT
[[ -s "${SCRIPT}" && ! -L "${SCRIPT}" ]] || { echo "ERROR: invalid script ${SCRIPT}" >&2; exit 1; }
[[ -d "${SUMMARY_ROOT}" && ! -L "${SUMMARY_ROOT}" ]] || { echo "ERROR: invalid summary root" >&2; exit 1; }
[[ ! -e "${FINAL_DIR}" && ! -e "${WORK_DIR}" && ! -e "${SOURCE_MANIFEST}" ]] || { echo "ERROR: refusing to overwrite paired-contrast output" >&2; exit 1; }

mkdir -p /home/szhao/log/codex_jobs
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai
set -u
echo "Start: $(date --iso-8601=seconds)"
python --version
{
    echo "# SHA256 source manifest; captured before paired AUROC contrast analysis"
    sha256sum "${SCRIPT}" "${SCRIPT_ROOT}/run_feature_set_transfer_rf_differences.sbatch" "${WORKFLOW_ROOT}/config/project_paths.sh"
} > "${SOURCE_MANIFEST}"
python "${SCRIPT}" --summary-root "${SUMMARY_ROOT}" --work-dir "${WORK_DIR}"
[[ "$(cat "${WORK_DIR}/RESULT_COMPLETE")" == "PASS" ]] || { echo "ERROR: completion marker missing" >&2; exit 1; }
mv "${SOURCE_MANIFEST}" "${WORK_DIR}/source_code.sha256"
SOURCE_MANIFEST=""
mv "${WORK_DIR}" "${FINAL_DIR}"
echo "Output: ${FINAL_DIR}"
echo "Finish: $(date --iso-8601=seconds)"
