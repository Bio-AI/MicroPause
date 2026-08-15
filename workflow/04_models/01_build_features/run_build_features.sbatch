#!/usr/bin/env bash
# Build one species-specific formal 1,827-feature matrix from frozen strict500 rows.
# Submit, do not run on bioe01:
# sbatch run_build_features.sbatch ecoli
# sbatch run_build_features.sbatch bsubtilis

#SBATCH --job-name=pause_features
#SBATCH --partition=bio
#SBATCH --time=06:00:00
#SBATCH --mem=20G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/pause_features_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/pause_features_%j.err

set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: sbatch $0 {ecoli|bsubtilis}" >&2
    exit 2
fi
SPECIES="$1"

source /data/szhao_data/03_xijun/03_workflow/config/project_paths.sh
SCRIPT="${WORKFLOW_ROOT}/03_models/01_build_features/build_handcrafted_features.py"
FEATURE_PARENT="${MODEL_RESULTS_ROOT}/${SPECIES}/01_features"
FINAL_DIR="${FEATURE_PARENT}/handcrafted_1827"
WORK_DIR="${FEATURE_PARENT}/.handcrafted_1827.work_${SLURM_JOB_ID:-manual}"

case "${SPECIES}" in
    ecoli)
        INPUT="${FROZEN_INPUT_ROOT}/ecoli/splits/block50kb_seed42_strict500_frozen/ecoli_posneg201.strict500_frozen.tsv"
        MANIFEST="${FROZEN_INPUT_ROOT}/ecoli/splits/block50kb_seed42_strict500_frozen/freeze_manifest.json"
        EXPECTED_ROWS=69726
        ;;
    bsubtilis)
        INPUT="${FROZEN_INPUT_ROOT}/bsubtilis/splits/block50kb_seed42_strict500_frozen/bsubtilis_posneg201.strict500_frozen.tsv"
        MANIFEST="${FROZEN_INPUT_ROOT}/bsubtilis/splits/block50kb_seed42_strict500_frozen/freeze_manifest.json"
        EXPECTED_ROWS=44150
        ;;
    *)
        echo "ERROR: species must be ecoli or bsubtilis" >&2
        exit 2
        ;;
esac

for path in "${SCRIPT}" "${INPUT}" "${MANIFEST}"; do
    if [[ ! -s "${path}" || -L "${path}" ]]; then
        echo "ERROR: missing or invalid input: ${path}" >&2
        exit 1
    fi
done
case "${FINAL_DIR}" in
    "${MODEL_RESULTS_ROOT}"/*/01_features/handcrafted_1827) ;;
    *) echo "ERROR: final output escaped model-result tree: ${FINAL_DIR}" >&2; exit 1 ;;
esac
case "${WORK_DIR}" in
    "${MODEL_RESULTS_ROOT}"/*/01_features/.handcrafted_1827.work_*) ;;
    *) echo "ERROR: work output escaped model-result tree: ${WORK_DIR}" >&2; exit 1 ;;
esac
if [[ -e "${FINAL_DIR}" || -e "${WORK_DIR}" ]]; then
    echo "ERROR: refusing to overwrite existing feature output" >&2
    exit 1
fi

mkdir -p /home/szhao/log/codex_jobs "${FEATURE_PARENT}"
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate struct
python --version
python -c 'import numpy, RNA; print("numpy", numpy.__version__); print("ViennaRNA", RNA.__version__)'
Rscript -e 'suppressPackageStartupMessages(library(DNAshapeR)); cat("DNAshapeR available\\n")'

echo "Start: $(date --iso-8601=seconds)"
echo "Species: ${SPECIES}"
echo "Input: ${INPUT}"
echo "Manifest: ${MANIFEST}"
python "${SCRIPT}" --species "${SPECIES}" --input "${INPUT}" --freeze-manifest "${MANIFEST}" --outdir "${WORK_DIR}"

python - "${WORK_DIR}" "${SPECIES}" "${EXPECTED_ROWS}" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

outdir = Path(sys.argv[1])
species = sys.argv[2]
expected_rows = int(sys.argv[3])
matrix = np.load(outdir / f"{species}_features_1827.npz", allow_pickle=True)
assert matrix["X"].shape == (expected_rows, 1827)
assert np.isfinite(matrix["X"]).all()
assert set(matrix["split"].astype(str)) == {"train", "val", "test"}
qc = dict(line.rstrip("\n").split("\t", 1) for line in (outdir / "feature_matrix_qc.tsv").open() if "\t" in line)
assert qc["status"] == "PASS"
assert int(qc["n_rows"]) == expected_rows
assert int(qc["n_features"]) == 1827
print("FINAL_QC_PASS")
PY

mv "${WORK_DIR}" "${FINAL_DIR}"
printf 'FEATURE_MATRIX_COMPLETE=PASS\n' > "${FINAL_DIR}/FEATURE_MATRIX_COMPLETE"
echo "Output: ${FINAL_DIR}"
echo "Finish: $(date --iso-8601=seconds)"
