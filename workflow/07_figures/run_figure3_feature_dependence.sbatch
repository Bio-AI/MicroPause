#!/usr/bin/env bash
# Render the stand-alone Figure 3 feature-dependence panels from frozen tables.

#SBATCH --job-name=figure3_features
#SBATCH --partition=bio
#SBATCH --time=00:10:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/figure3_features_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/figure3_features_%j.err

set -eo pipefail

PROJECT_ROOT=/data/szhao_data/03_xijun
WORKFLOW_ROOT=${PROJECT_ROOT}/03_workflow/07_figures
SCRIPT=${WORKFLOW_ROOT}/plot_figure3_feature_dependence.py
FINAL_ROOT=${PROJECT_ROOT}/05_results/06_figure_source_data/figure3_feature_dependence
WORK_DIR=${FINAL_ROOT}.work_${SLURM_JOB_ID:-manual}
SOURCE_MANIFEST=${WORK_DIR}.source_code.sha256

cleanup() {
    [[ -z ${SOURCE_MANIFEST:-} ]] || rm -f -- "${SOURCE_MANIFEST}"
}
trap cleanup EXIT

[[ -s ${SCRIPT} && ! -L ${SCRIPT} ]] || { echo "ERROR: invalid plotting script: ${SCRIPT}" >&2; exit 1; }
[[ -d ${FINAL_ROOT} && ! -L ${FINAL_ROOT} ]] || { echo "ERROR: expected regular Figure 3 output directory: ${FINAL_ROOT}" >&2; exit 1; }
[[ ! -e ${WORK_DIR} && ! -e ${SOURCE_MANIFEST} ]] || { echo "ERROR: temporary Figure 3 output already exists" >&2; exit 1; }
FINAL_FILES=(
    f3_1_group_permutation.png f3_1_group_permutation.pdf f3_1_group_permutation_source.tsv
    f3_2_group_ablation.png f3_2_group_ablation.pdf f3_2_group_ablation_source.tsv
    f3_3_ecoli_top_individual_features.png f3_3_ecoli_top_individual_features.pdf f3_3_ecoli_top_individual_features_source.tsv
    f3_4_bsubtilis_top_individual_features.png f3_4_bsubtilis_top_individual_features.pdf f3_4_bsubtilis_top_individual_features_source.tsv
    f3_5_shape_kmer_redundancy.png f3_5_shape_kmer_redundancy.pdf f3_5_shape_kmer_redundancy_source.tsv
    figure3_asset_manifest.tsv figure3_input_manifest.tsv plot_metadata.json PLOT_COMPLETE source_code.sha256
)
for name in "${FINAL_FILES[@]}"; do
    [[ -f ${FINAL_ROOT}/${name} && ! -L ${FINAL_ROOT}/${name} ]] || { echo "ERROR: invalid approved replacement target: ${FINAL_ROOT}/${name}" >&2; exit 1; }
done

mkdir -p /home/szhao/log/codex_jobs
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai
set -u
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}

echo "Start: $(date --iso-8601=seconds)"
python --version
python -c 'import matplotlib, numpy, pandas; print("matplotlib", matplotlib.__version__); print("numpy", numpy.__version__); print("pandas", pandas.__version__)'
sha256sum "${SCRIPT}" "${WORKFLOW_ROOT}/run_figure3_feature_dependence.sbatch" > "${SOURCE_MANIFEST}"
python "${SCRIPT}" --project-root "${PROJECT_ROOT}" --work-dir "${WORK_DIR}"
[[ $(cat "${WORK_DIR}/PLOT_COMPLETE") == PASS ]] || { echo "ERROR: Figure 3 completion marker missing" >&2; exit 1; }
mv "${SOURCE_MANIFEST}" "${WORK_DIR}/source_code.sha256"
SOURCE_MANIFEST=""
for name in "${FINAL_FILES[@]}"; do
    [[ -s ${WORK_DIR}/${name} && ! -L ${WORK_DIR}/${name} ]] || { echo "ERROR: staged Figure 3 asset missing: ${name}" >&2; exit 1; }
done
for name in "${FINAL_FILES[@]}"; do
    rm -f -- "${FINAL_ROOT}/${name}"
    mv "${WORK_DIR}/${name}" "${FINAL_ROOT}/${name}"
done
rmdir -- "${WORK_DIR}"
echo "Output: ${FINAL_ROOT}"
echo "Finish: $(date --iso-8601=seconds)"
