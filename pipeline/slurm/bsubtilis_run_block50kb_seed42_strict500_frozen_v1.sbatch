#!/bin/bash
#SBATCH --job-name=bsub_split500_v1
#SBATCH --partition=bio
#SBATCH --time=02:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_split500_v1_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_split500_v1_%j.err

set -eo pipefail

PROJECT=/data/szhao_data/03_Bacterial/species/bsubtilis
DATA_DIR="${PROJECT}/results/model_input/shared_summit_201bp_stratified_matched_negative_v1"
FINAL_ROOT="${DATA_DIR}/splits"
WORK_ROOT="${DATA_DIR}/splits.work_${SLURM_JOB_ID:-manual}"
SCRIPT="${PROJECT}/scripts/bsubtilis_make_block50kb_seed42_strict500_frozen_v1.py"
INPUT="${DATA_DIR}/bsubtilis_shared_summit_posneg201_matched.tsv"

case "${FINAL_ROOT}" in
    "${PROJECT}"/results/model_input/*/splits) ;;
    *) echo "ERROR: final output escaped approved B. subtilis model_input tree: ${FINAL_ROOT}" >&2; exit 1 ;;
esac
case "${WORK_ROOT}" in
    "${PROJECT}"/results/model_input/*/splits.work_*) ;;
    *) echo "ERROR: work output escaped approved B. subtilis model_input tree: ${WORK_ROOT}" >&2; exit 1 ;;
esac
if [[ ! -s "${INPUT}" || -L "${INPUT}" ]]; then
    echo "ERROR: missing or invalid input: ${INPUT}" >&2
    exit 1
fi
if [[ ! -s "${SCRIPT}" || -L "${SCRIPT}" ]]; then
    echo "ERROR: missing or invalid script: ${SCRIPT}" >&2
    exit 1
fi
if [[ -e "${FINAL_ROOT}" ]]; then
    echo "ERROR: refusing to overwrite existing final output: ${FINAL_ROOT}" >&2
    exit 1
fi
if [[ -e "${WORK_ROOT}" ]]; then
    echo "ERROR: refusing to overwrite existing work output: ${WORK_ROOT}" >&2
    exit 1
fi

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai
python --version

echo "Start: $(date --iso-8601=seconds)"
echo "Host: $(hostname)"
echo "Input: ${INPUT}"
echo "Work output: ${WORK_ROOT}"
echo "Final output: ${FINAL_ROOT}"
echo "Parameters: block=50000 seed=42 ratios=0.70/0.15/0.15 attempts=80000 strict_distance=500"

python "${SCRIPT}" --out-root "${WORK_ROOT}"

python - "${WORK_ROOT}/block50kb_seed42_strict500_frozen/freeze_manifest.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as handle:
    manifest = json.load(handle)
assert manifest["status"] == "PASS"
assert manifest["source_rows"] == 44424
assert manifest["cross_split_min_center_distance_bp"] > 500
assert manifest["cross_split_pairs_le_500_after_filter"] == 0
assert sum(manifest["strict_split_counts"].values()) == manifest["strict_rows"]
print("FINAL_QC_PASS")
PY

mv "${WORK_ROOT}" "${FINAL_ROOT}"

cat "${FINAL_ROOT}/block50kb_seed42_strict500_frozen/freeze_qc.tsv"
cat "${FINAL_ROOT}/block50kb_seed42_strict500_frozen/strict500_filter_qc.tsv"
cat "${FINAL_ROOT}/block50kb_seed42_strict500_frozen/freeze_manifest.json"
echo "Output: ${FINAL_ROOT}"
echo "Finish: $(date --iso-8601=seconds)"
