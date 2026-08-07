#!/bin/bash
#SBATCH --job-name=bsub_s201_v1
#SBATCH --partition=bio
#SBATCH --time=02:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_s201_v1_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_s201_v1_%j.err

set -euo pipefail

PROJECT=/data/szhao_data/03_Bacterial/species/bsubtilis
OUT_DIR="${PROJECT}/results/shared_summit_201bp_mapq10_min30_l200_d2_v1"
WORK_DIR="${OUT_DIR}.work_${SLURM_JOB_ID:-manual}"
SCRIPT="${PROJECT}/scripts/bsubtilis_build_shared_summit_201bp_mapq10_min30_l200_d2_v1.py"

case "${OUT_DIR}" in
    "${PROJECT}"/results/*) ;;
    *) echo "ERROR: output path escaped project results tree: ${OUT_DIR}" >&2; exit 1 ;;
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

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan
python --version

echo "Start: $(date --iso-8601=seconds)"
echo "Host: $(hostname)"
echo "Scope: shared-summit selection and positive 201 bp windows only"

python "${SCRIPT}" --outdir "${WORK_DIR}"

if ! grep -q $'^status\tPASS$' "${WORK_DIR}/summary/shared_summit_201bp_qc.tsv"; then
    echo "ERROR: shared-summit QC did not pass" >&2
    exit 1
fi

mv "${WORK_DIR}" "${OUT_DIR}"

cat "${OUT_DIR}/summary/shared_summit_201bp_qc.tsv"
echo "Output: ${OUT_DIR}"
echo "Finish: $(date --iso-8601=seconds)"
