#!/bin/bash
#SBATCH --job-name=bsub_ffmat_v1
#SBATCH --partition=bio
#SBATCH --time=06:00:00
#SBATCH --mem=20G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_ffmat_v1_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_ffmat_v1_%j.err

set -eo pipefail

PROJECT=/data/szhao_data/03_Bacterial/species/bsubtilis
FEATURE_PARENT="${PROJECT}/results/model_input/shared_summit_201bp_stratified_matched_negative_v1/features"
FINAL_DIR="${FEATURE_PARENT}/full_feature_rf_v2_dnashape_strict500_frozen_v1"
WORK_DIR="${FINAL_DIR}.work_${SLURM_JOB_ID:-manual}"
SCRIPT="${PROJECT}/scripts/bsubtilis_make_full_feature_rf_v2_dnashape_strict500_frozen_v1.py"
INPUT="${PROJECT}/results/model_input/shared_summit_201bp_stratified_matched_negative_v1/splits/block50kb_seed42_strict500_frozen/bsubtilis_posneg201.strict500_frozen.tsv"

case "${FINAL_DIR}" in
    "${PROJECT}"/results/model_input/*/features/full_feature_rf_v2_dnashape_strict500_frozen_v1) ;;
    *) echo "ERROR: final output escaped approved B. subtilis feature tree: ${FINAL_DIR}" >&2; exit 1 ;;
esac
case "${WORK_DIR}" in
    "${PROJECT}"/results/model_input/*/features/full_feature_rf_v2_dnashape_strict500_frozen_v1.work_*) ;;
    *) echo "ERROR: work output escaped approved B. subtilis feature tree: ${WORK_DIR}" >&2; exit 1 ;;
esac
if [[ ! -s "${INPUT}" || -L "${INPUT}" ]]; then
    echo "ERROR: missing or invalid frozen input: ${INPUT}" >&2
    exit 1
fi
if [[ ! -s "${SCRIPT}" || -L "${SCRIPT}" ]]; then
    echo "ERROR: missing or invalid feature wrapper: ${SCRIPT}" >&2
    exit 1
fi
if [[ -e "${FINAL_DIR}" || -e "${WORK_DIR}" ]]; then
    echo "ERROR: refusing to overwrite existing final or work feature output" >&2
    exit 1
fi

mkdir -p "${FEATURE_PARENT}"
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate struct
python --version
python -c 'import numpy, RNA; print("numpy", numpy.__version__); print("ViennaRNA", RNA.__version__)'
Rscript -e 'suppressPackageStartupMessages(library(DNAshapeR))'

echo "Start: $(date --iso-8601=seconds)"
echo "Host: $(hostname)"
echo "Input: ${INPUT}"
echo "Feature groups: GC, kmer3/4/5, positional nucleotide, stacking, RNA-DNA hybrid approximation, RNA hairpin MFE, G4, DNAshapeR"
echo "Expected matrix: 44150 rows x 1827 features"

python "${SCRIPT}" --outdir "${WORK_DIR}" --final-outdir "${FINAL_DIR}"

python - "${WORK_DIR}/build_manifest.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as handle:
    manifest = json.load(handle)
assert manifest["status"] == "PASS"
assert manifest["n_rows"] == 44150
assert manifest["n_features"] == 1827
assert manifest["split_counts"] == {"train": 31005, "val": 6594, "test": 6551}
assert manifest["finite_fraction"] == 1.0
assert len(manifest["feature_group_counts"]) == 10
print("FINAL_QC_PASS")
PY

mv "${WORK_DIR}" "${FINAL_DIR}"

cat "${FINAL_DIR}/feature_group_counts.tsv"
cat "${FINAL_DIR}/feature_matrix_qc_summary.tsv"
cat "${FINAL_DIR}/build_manifest.json"
echo "Output: ${FINAL_DIR}"
echo "Finish: $(date --iso-8601=seconds)"
