#!/bin/bash
#SBATCH --job-name=bsub_lr_v1
#SBATCH --partition=bio
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_lr_v1_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_lr_v1_%j.err

set -eo pipefail

PROJECT=/data/szhao_data/03_Bacterial/species/bsubtilis
FINAL_DIR="${PROJECT}/results/model_lr/full_feature_l2_strict500_seed42_v1"
WORK_DIR="${FINAL_DIR}.work_${SLURM_JOB_ID:-manual}"
SCRIPT="${PROJECT}/scripts/bsubtilis_train_l2_lr_strict500_seed42_v1.py"
MATRIX="${PROJECT}/results/model_input/shared_summit_201bp_stratified_matched_negative_v1/features/full_feature_rf_v2_dnashape_strict500_frozen_v1/bsubtilis_full_feature_rf_v2_dnashape_strict500_frozen_matrix.npz"

case "${FINAL_DIR}" in
    "${PROJECT}"/results/model_lr/full_feature_l2_strict500_seed42_v1) ;;
    *) echo "ERROR: LR output escaped approved B. subtilis tree" >&2; exit 1 ;;
esac
if [[ ! -s "${MATRIX}" || -L "${MATRIX}" || ! -s "${SCRIPT}" || -L "${SCRIPT}" ]]; then
    echo "ERROR: missing or invalid LR input/script" >&2
    exit 1
fi
if [[ -e "${FINAL_DIR}" || -e "${WORK_DIR}" ]]; then
    echo "ERROR: refusing to overwrite LR output" >&2
    exit 1
fi

mkdir -p "${PROJECT}/results/model_lr"
export PYTHONHASHSEED=42
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

echo "Start: $(date --iso-8601=seconds)"
echo "Host: $(hostname)"
echo "Model: L2 LR, train-only scaling, validation-selected C, 44150 x 1827 strict500 frozen matrix"
python -u "${SCRIPT}" --outdir "${WORK_DIR}" --final-outdir "${FINAL_DIR}"
python - "${WORK_DIR}/training_manifest.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as handle:
    manifest = json.load(handle)
assert manifest["status"] == "PASS"
assert manifest["n_rows"] == 44150
assert manifest["n_features"] == 1827
assert manifest["test_used_for_scaling_or_selection"] is False
print("LR_MANIFEST_PASS")
PY
mv "${WORK_DIR}" "${FINAL_DIR}"
cat "${FINAL_DIR}/c_grid_validation.tsv"
cat "${FINAL_DIR}/metrics.tsv"
echo "Output: ${FINAL_DIR}"
echo "Finish: $(date --iso-8601=seconds)"
