#!/bin/bash
#SBATCH --job-name=bsub_neg201_v1
#SBATCH --partition=bio
#SBATCH --time=06:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_neg201_v1_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_neg201_v1_%j.err

set -eo pipefail

PROJECT=/data/szhao_data/03_Bacterial/species/bsubtilis
OUT_DIR="${PROJECT}/results/model_input/shared_summit_201bp_stratified_matched_negative_v1"
WORK_DIR="${OUT_DIR}.work_${SLURM_JOB_ID:-manual}"
SCRIPT="${PROJECT}/scripts/bsubtilis_build_shared_summit_201bp_stratified_matched_negative_v1.py"

case "${OUT_DIR}" in
    "${PROJECT}"/results/model_input/*) ;;
    *) echo "ERROR: output path escaped B. subtilis model_input tree: ${OUT_DIR}" >&2; exit 1 ;;
esac
if [[ ! -s "${SCRIPT}" || -L "${SCRIPT}" ]]; then
    echo "ERROR: missing or invalid script: ${SCRIPT}" >&2
    exit 1
fi
if [[ -e "${OUT_DIR}" ]]; then
    echo "ERROR: refusing to overwrite existing output: ${OUT_DIR}" >&2
    exit 1
fi
if [[ -e "${WORK_DIR}" ]]; then
    echo "ERROR: work directory already exists: ${WORK_DIR}" >&2
    exit 1
fi

mkdir -p "${PROJECT}/results/model_input"
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai
python --version

echo "Start: $(date --iso-8601=seconds)"
echo "Host: $(hostname)"
echo "Scope: one-to-one stratified matched-negative construction only"

python "${SCRIPT}" --outdir "${WORK_DIR}"

if ! grep -q $'^status\tPASS$' "${WORK_DIR}/summary/matched_negative_summary.tsv"; then
    echo "ERROR: matched-negative QC did not pass; retaining isolated work directory" >&2
    exit 1
fi

mv "${WORK_DIR}" "${OUT_DIR}"

cat "${OUT_DIR}/summary/matched_negative_summary.tsv"
echo "Output: ${OUT_DIR}"
echo "Finish: $(date --iso-8601=seconds)"
