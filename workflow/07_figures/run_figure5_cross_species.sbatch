#!/usr/bin/env bash
# Render the final Figure 5 panels from frozen analysis outputs.

#SBATCH --job-name=figure5_cross_species
#SBATCH --partition=bio
#SBATCH --time=00:10:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/figure5_cross_species_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/figure5_cross_species_%j.err

set -eo pipefail

PROJECT_ROOT=/data/szhao_data/03_xijun
WORKFLOW_ROOT=${PROJECT_ROOT}/03_workflow/07_figures
SCRIPT=${WORKFLOW_ROOT}/plot_figure5_cross_species.py
FINAL_ROOT=${PROJECT_ROOT}/05_results/06_figure_source_data/figure5_cross_species
WORK_DIR=${FINAL_ROOT}.work_main_${SLURM_JOB_ID}
FINAL_FILES=(
    f5_1_ecoli_to_bsubtilis.png f5_1_ecoli_to_bsubtilis.pdf
    f5_1_bsubtilis_to_ecoli.png f5_1_bsubtilis_to_ecoli.pdf f5_1_transfer_source.tsv
    f5_2_ecoli_to_bsubtilis.png f5_2_ecoli_to_bsubtilis.pdf
    f5_2_bsubtilis_to_ecoli.png f5_2_bsubtilis_to_ecoli.pdf f5_2_feature_set_comparison_source.tsv
    f5_3_training_size_control.png f5_3_training_size_control.pdf f5_3_training_size_control_source.tsv f5_3_training_size_replicates_source.tsv
    figure5_main_input_manifest.tsv figure5_main_asset_manifest.tsv plot_metadata.json source_code.sha256 F5_MAIN_COMPLETE
)

[[ -s ${SCRIPT} && ! -L ${SCRIPT} ]] || { echo "ERROR: invalid plotting script" >&2; exit 1; }
[[ -d ${FINAL_ROOT} && ! -L ${FINAL_ROOT} ]] || { echo "ERROR: invalid Figure 5 directory" >&2; exit 1; }
[[ ! -e ${WORK_DIR} && ! -L ${WORK_DIR} ]] || { echo "ERROR: staging directory already exists" >&2; exit 1; }
[[ -f ${FINAL_ROOT}/f5_1_transfer_source.tsv || -f ${FINAL_ROOT}/f5_1_within_species_vs_transfer_source.tsv ]] || { echo "ERROR: missing transfer source" >&2; exit 1; }
for name in f5_3_training_size_control_source.tsv f5_3_training_size_replicates_source.tsv; do
    [[ -f ${FINAL_ROOT}/${name} && ! -L ${FINAL_ROOT}/${name} ]] || { echo "ERROR: missing source ${name}" >&2; exit 1; }
done

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai
set -u
python "${SCRIPT}" --project-root "${PROJECT_ROOT}" --source-root "${FINAL_ROOT}" --out "${WORK_DIR}"
[[ $(cat "${WORK_DIR}/PLOT_COMPLETE") == PASS ]] || { echo "ERROR: missing completion marker" >&2; exit 1; }
sha256sum "${SCRIPT}" "${WORKFLOW_ROOT}/run_figure5_cross_species.sbatch" > "${WORK_DIR}/source_code.sha256"
mv "${WORK_DIR}/PLOT_COMPLETE" "${WORK_DIR}/F5_MAIN_COMPLETE"
for name in "${FINAL_FILES[@]}"; do
    [[ -s ${WORK_DIR}/${name} && ! -L ${WORK_DIR}/${name} ]] || { echo "ERROR: staged asset missing ${name}" >&2; exit 1; }
done
for name in "${FINAL_FILES[@]}"; do
    if [[ -e ${FINAL_ROOT}/${name} || -L ${FINAL_ROOT}/${name} ]]; then
        [[ -f ${FINAL_ROOT}/${name} && ! -L ${FINAL_ROOT}/${name} ]] || { echo "ERROR: invalid approved replacement target ${FINAL_ROOT}/${name}" >&2; exit 1; }
        rm -f -- "${FINAL_ROOT}/${name}"
    fi
    mv "${WORK_DIR}/${name}" "${FINAL_ROOT}/${name}"
done
rmdir -- "${WORK_DIR}"
