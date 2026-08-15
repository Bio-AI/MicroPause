#!/usr/bin/env bash
# Render final standalone Figure 6 panels from frozen transcript-region statistics.

#SBATCH --job-name=figure6_transcript_regions
#SBATCH --partition=bio
#SBATCH --time=00:10:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/figure6_transcript_regions_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/figure6_transcript_regions_%j.err

set -eo pipefail

PROJECT_ROOT=/data/szhao_data/03_xijun
WORKFLOW_ROOT=${PROJECT_ROOT}/03_workflow/07_figures
SCRIPT=${WORKFLOW_ROOT}/plot_figure6_transcript_regions.py
FINAL_ROOT=${PROJECT_ROOT}/05_results/06_figure_source_data/figure6_transcript_regions
WORK_DIR=${FINAL_ROOT}.work_${SLURM_JOB_ID}
FINAL_FILES=(
    f6_1_transcript_region_scheme.png f6_1_transcript_region_scheme.pdf
    f6_2_ecoli_region_effects.png f6_2_ecoli_region_effects.pdf
    f6_3_bsubtilis_region_effects.png f6_3_bsubtilis_region_effects.pdf
    f6_region_effects_source.tsv f6_occurrence_summary_source.tsv
    figure6_input_manifest.tsv figure6_asset_manifest.tsv plot_metadata.json
    source_code.sha256 F6_COMPLETE
)

[[ -s ${SCRIPT} && ! -L ${SCRIPT} ]] || { echo "ERROR: invalid plotting script" >&2; exit 1; }
[[ -d ${FINAL_ROOT} && ! -L ${FINAL_ROOT} ]] || { echo "ERROR: invalid Figure 6 directory" >&2; exit 1; }
[[ ! -e ${WORK_DIR} && ! -L ${WORK_DIR} ]] || { echo "ERROR: staging directory already exists" >&2; exit 1; }
for name in occurrence_summary.tsv occurrence_vs_internal_cds.tsv region_definition_v1.md; do
    [[ -f ${FINAL_ROOT}/${name} && ! -L ${FINAL_ROOT}/${name} ]] || { echo "ERROR: missing source ${name}" >&2; exit 1; }
done

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai
set -u
python "${SCRIPT}" --source-root "${FINAL_ROOT}" --out "${WORK_DIR}"
[[ $(cat "${WORK_DIR}/PLOT_COMPLETE") == PASS ]] || { echo "ERROR: missing completion marker" >&2; exit 1; }
sha256sum "${SCRIPT}" "${WORKFLOW_ROOT}/run_figure6_transcript_regions.sbatch" > "${WORK_DIR}/source_code.sha256"
mv "${WORK_DIR}/PLOT_COMPLETE" "${WORK_DIR}/F6_COMPLETE"
for name in "${FINAL_FILES[@]}"; do
    [[ -s ${WORK_DIR}/${name} && ! -L ${WORK_DIR}/${name} ]] || { echo "ERROR: staged asset missing ${name}" >&2; exit 1; }
done
for name in "${FINAL_FILES[@]}"; do
    if [[ -e ${FINAL_ROOT}/${name} || -L ${FINAL_ROOT}/${name} ]]; then
        [[ -f ${FINAL_ROOT}/${name} && ! -L ${FINAL_ROOT}/${name} ]] || { echo "ERROR: invalid replacement target ${FINAL_ROOT}/${name}" >&2; exit 1; }
        rm -f -- "${FINAL_ROOT}/${name}"
    fi
    mv "${WORK_DIR}/${name}" "${FINAL_ROOT}/${name}"
done
rmdir -- "${WORK_DIR}"
