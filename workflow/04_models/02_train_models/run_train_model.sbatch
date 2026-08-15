#!/usr/bin/env bash
# Formal within-species model training. Examples:
# sbatch run_train_model.sbatch ecoli rf
# sbatch run_train_model.sbatch bsubtilis lr
# sbatch run_train_model.sbatch ecoli cnn 42

#SBATCH --job-name=pause_train
#SBATCH --partition=bio
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=/home/szhao/log/codex_jobs/pause_train_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/pause_train_%j.err

set -eo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: sbatch $0 {ecoli|bsubtilis} {rf|lr|cnn} [cnn_seed]" >&2
    exit 2
fi
SPECIES="$1"
MODEL="$2"
SEED="${3:-}"

source /data/szhao_data/03_xijun/03_workflow/config/project_paths.sh
SCRIPT_ROOT="${WORKFLOW_ROOT}/03_models/02_train_models"
FEATURE_DIR="${MODEL_RESULTS_ROOT}/${SPECIES}/01_features/handcrafted_1827"
RESULT_PARENT="${MODEL_RESULTS_ROOT}/${SPECIES}/02_training"

case "${SPECIES}" in
    ecoli)
        FROZEN_DIR="${FROZEN_INPUT_ROOT}/ecoli/splits/block50kb_seed42_strict500_frozen"
        FROZEN_TSV="${FROZEN_DIR}/ecoli_posneg201.strict500_frozen.tsv"
        MATRIX="${FEATURE_DIR}/ecoli_features_1827.npz"
        ;;
    bsubtilis)
        FROZEN_DIR="${FROZEN_INPUT_ROOT}/bsubtilis/splits/block50kb_seed42_strict500_frozen"
        FROZEN_TSV="${FROZEN_DIR}/bsubtilis_posneg201.strict500_frozen.tsv"
        MATRIX="${FEATURE_DIR}/bsubtilis_features_1827.npz"
        ;;
    *) echo "ERROR: species must be ecoli or bsubtilis" >&2; exit 2 ;;
esac

case "${MODEL}" in
    rf)
        [[ -z "${SEED}" ]] || { echo "ERROR: RF uses fixed seed 42; do not pass a third argument" >&2; exit 2; }
        SCRIPT="${SCRIPT_ROOT}/train_rf.py"
        FINAL_DIR="${RESULT_PARENT}/rf"
        ;;
    lr)
        [[ -z "${SEED}" ]] || { echo "ERROR: LR uses fixed seed 42; do not pass a third argument" >&2; exit 2; }
        SCRIPT="${SCRIPT_ROOT}/train_logistic_regression.py"
        FINAL_DIR="${RESULT_PARENT}/lr"
        ;;
    cnn)
        [[ "${SEED}" =~ ^(42|1|2)$ ]] || { echo "ERROR: CNN seed must be 42, 1, or 2" >&2; exit 2; }
        SCRIPT="${SCRIPT_ROOT}/train_cnn.py"
        FINAL_DIR="${RESULT_PARENT}/cnn/seed_${SEED}"
        ;;
    *) echo "ERROR: model must be rf, lr, or cnn" >&2; exit 2 ;;
esac

WORK_DIR="${FINAL_DIR}.work_${SLURM_JOB_ID:-manual}"
SOURCE_MANIFEST="${WORK_DIR}.source_code.sha256"

cleanup_source_manifest() {
    [[ -z "${SOURCE_MANIFEST:-}" ]] || rm -f -- "${SOURCE_MANIFEST}"
}
trap cleanup_source_manifest EXIT

for path in "${SCRIPT}" "${MATRIX}" "${FEATURE_DIR}/row_metadata.tsv" "${FEATURE_DIR}/feature_matrix_qc.tsv" "${FROZEN_TSV}" "${FROZEN_DIR}/freeze_manifest.json"; do
    [[ -s "${path}" && ! -L "${path}" ]] || { echo "ERROR: missing or invalid input: ${path}" >&2; exit 1; }
done
case "${FINAL_DIR}" in "${MODEL_RESULTS_ROOT}"/*/02_training/*) ;; *) echo "ERROR: unsafe output path" >&2; exit 1 ;; esac
[[ ! -e "${FINAL_DIR}" && ! -e "${WORK_DIR}" ]] || { echo "ERROR: refusing to overwrite output" >&2; exit 1; }

mkdir -p /home/szhao/log/codex_jobs "$(dirname "${FINAL_DIR}")"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai
set -u
python --version
python -c 'import joblib, numpy, sklearn, torch; print("numpy", numpy.__version__); print("sklearn", sklearn.__version__); print("torch", torch.__version__)'
echo "Start: $(date --iso-8601=seconds)"
echo "Species: ${SPECIES}; model: ${MODEL}; seed: ${SEED:-42}"

{
    echo "# SHA256 source manifest; captured before model execution"
    echo "# Paths are relative to /data/szhao_data/03_xijun"
    sha256sum \
        "${SCRIPT_ROOT}/run_train_model.sbatch" \
        "${WORKFLOW_ROOT}/config/project_paths.sh" \
        "${SCRIPT_ROOT}/model_data.py" \
        "${SCRIPT}"
} > "${SOURCE_MANIFEST}"

if [[ "${MODEL}" == "cnn" ]]; then
    python "${SCRIPT}" --species "${SPECIES}" --input "${FROZEN_TSV}" --freeze-manifest "${FROZEN_DIR}/freeze_manifest.json" --seed "${SEED}" --outdir "${WORK_DIR}"
else
    python "${SCRIPT}" --species "${SPECIES}" --matrix "${MATRIX}" --metadata "${FEATURE_DIR}/row_metadata.tsv" --feature-qc "${FEATURE_DIR}/feature_matrix_qc.tsv" --outdir "${WORK_DIR}"
fi

[[ "$(cat "${WORK_DIR}/TRAINING_COMPLETE")" == "TRAINING_COMPLETE=PASS" ]] || { echo "ERROR: training marker missing" >&2; exit 1; }
mv "${SOURCE_MANIFEST}" "${WORK_DIR}/source_code.sha256"
SOURCE_MANIFEST=""
mv "${WORK_DIR}" "${FINAL_DIR}"
echo "Output: ${FINAL_DIR}"
echo "Finish: $(date --iso-8601=seconds)"
