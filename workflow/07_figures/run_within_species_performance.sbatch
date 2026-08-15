#!/usr/bin/env bash
# Render independent Figure 2 within-species performance panels from frozen Test outputs.

#SBATCH --job-name=figure2_performance
#SBATCH --partition=bio
#SBATCH --time=00:10:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/figure2_performance_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/figure2_performance_%j.err

set -eo pipefail

PROJECT_ROOT=/data/szhao_data/03_xijun
WORKFLOW_ROOT=${PROJECT_ROOT}/03_workflow/07_figures
SCRIPT=${WORKFLOW_ROOT}/plot_within_species_performance.py
MODEL_ROOT=${PROJECT_ROOT}/05_results/02_models
FINAL_ROOT=${PROJECT_ROOT}/05_results/06_figure_source_data/figure2_within_species
WORK_DIR=${FINAL_ROOT}.work_${SLURM_JOB_ID:-manual}
SOURCE_MANIFEST=${WORK_DIR}.source_code.sha256

cleanup() {
    [[ -z ${SOURCE_MANIFEST:-} ]] || rm -f -- "${SOURCE_MANIFEST}"
}
trap cleanup EXIT

[[ -s ${SCRIPT} && ! -L ${SCRIPT} ]] || { echo "ERROR: invalid plotting script: ${SCRIPT}" >&2; exit 1; }
for species in ecoli bsubtilis; do
    comparison=${MODEL_ROOT}/${species}/comparison
    for input in source_data_roc_curves.tsv source_data_pr_curves.tsv source_data_test_metrics.tsv; do
        [[ -s ${comparison}/${input} && ! -L ${comparison}/${input} ]] || { echo "ERROR: invalid Figure 2 input: ${comparison}/${input}" >&2; exit 1; }
    done
    [[ -s ${MODEL_ROOT}/${species}/cnn/summary/mean_sd_summary.tsv && ! -L ${MODEL_ROOT}/${species}/cnn/summary/mean_sd_summary.tsv ]] || { echo "ERROR: missing CNN seed summary for ${species}" >&2; exit 1; }
    valid_marker=false
    for marker in ${comparison}/SOURCE_DATA_COMPLETE ${comparison}/FIGURE_COMPLETE; do
        if [[ -f ${marker} && ! -L ${marker} ]]; then
            value=$(tr '[:upper:]' '[:lower:]' < "${marker}")
            [[ ${value} == done || ${value} == pass || ${value} == complete ]] && valid_marker=true
        fi
    done
    ${valid_marker} || { echo "ERROR: no valid source-data marker for ${species}" >&2; exit 1; }
done
[[ -d ${FINAL_ROOT} && ! -L ${FINAL_ROOT} ]] || { echo "ERROR: expected regular Figure 2 output directory: ${FINAL_ROOT}" >&2; exit 1; }
[[ ! -e ${WORK_DIR} && ! -e ${SOURCE_MANIFEST} ]] || { echo "ERROR: temporary Figure 2 output already exists" >&2; exit 1; }
REPLACE_FILES=(
    f2_1_ecoli_roc.png f2_1_ecoli_roc.pdf
    f2_2_ecoli_precision_recall.png f2_2_ecoli_precision_recall.pdf
    f2_3_bsubtilis_roc.png f2_3_bsubtilis_roc.pdf
    f2_4_bsubtilis_precision_recall.png f2_4_bsubtilis_precision_recall.pdf
    plot_metadata.json
    source_code.sha256
)
for name in "${REPLACE_FILES[@]}"; do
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
python -c 'import matplotlib, pandas; print("matplotlib", matplotlib.__version__); print("pandas", pandas.__version__)'
sha256sum "${SCRIPT}" "${WORKFLOW_ROOT}/run_within_species_performance.sbatch" > "${SOURCE_MANIFEST}"
python "${SCRIPT}" --model-root "${MODEL_ROOT}" --work-dir "${WORK_DIR}"
[[ $(cat "${WORK_DIR}/PLOT_COMPLETE") == PASS ]] || { echo "ERROR: Figure 2 completion marker missing" >&2; exit 1; }
mv "${SOURCE_MANIFEST}" "${WORK_DIR}/source_code.sha256"
SOURCE_MANIFEST=""
for name in "${REPLACE_FILES[@]}"; do
    [[ -s ${WORK_DIR}/${name} && ! -L ${WORK_DIR}/${name} ]] || { echo "ERROR: staged Figure 2 asset missing: ${name}" >&2; exit 1; }
done
for name in "${REPLACE_FILES[@]}"; do
    rm -f -- "${FINAL_ROOT}/${name}"
    mv "${WORK_DIR}/${name}" "${FINAL_ROOT}/${name}"
done
STAGE_ONLY_FILES=(
    f2_5_test_auroc_by_model.png f2_5_test_auroc_by_model.pdf
    f2_roc_curve_source.tsv f2_precision_recall_curve_source.tsv f2_test_metric_source.tsv
    figure2_asset_manifest.tsv figure2_input_manifest.tsv PLOT_COMPLETE
)
for name in "${STAGE_ONLY_FILES[@]}"; do
    rm -f -- "${WORK_DIR}/${name}"
done
rmdir -- "${WORK_DIR}"
echo "Output: ${FINAL_ROOT}"
echo "Finish: $(date --iso-8601=seconds)"
