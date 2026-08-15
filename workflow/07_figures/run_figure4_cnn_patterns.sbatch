#!/bin/bash
#SBATCH --job-name=figure4_cnn_patterns
#SBATCH --partition=bio
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/home/szhao/log/codex_jobs/figure4_cnn_patterns_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/figure4_cnn_patterns_%j.err

set -euo pipefail
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-}"
export xml_catalog_files_libxml2="${xml_catalog_files_libxml2:-}"

WORKFLOW_ROOT=/data/szhao_data/03_xijun/03_workflow/07_figures
FINAL_ROOT=/data/szhao_data/03_xijun/05_results/06_figure_source_data/figure4
SCRIPT=${WORKFLOW_ROOT}/plot_figure4_cnn_patterns.py
WORK_DIR=${FINAL_ROOT}.work_${SLURM_JOB_ID:-manual}
REPLACE_FILES=(
  f4_1_deepshap_position_profiles.png f4_1_deepshap_position_profiles.pdf
  f4_2_ecoli_contribution_patterns.png f4_2_ecoli_contribution_patterns.pdf
  f4_3_bsubtilis_contribution_patterns.png f4_3_bsubtilis_contribution_patterns.pdf
  f4_4_pattern_replication.png f4_4_pattern_replication.pdf
  f4_5_hcr_motif_enrichment.png f4_5_hcr_motif_enrichment.pdf
  f4_1_deepshap_position_profiles_source.tsv
  f4_2_f4_3_pattern_logo_source.tsv
  f4_4_confirmation_fraction_source.tsv
  f4_4_confirmed_pattern_correlation_source.tsv
  f4_5_hcr_motif_enrichment_source.tsv
  figure4_input_manifest.tsv source_code.sha256 plot_metadata.json PLOT_COMPLETE
)

[[ -d ${FINAL_ROOT} && ! -L ${FINAL_ROOT} ]] || { echo "ERROR: invalid Figure 4 output root" >&2; exit 1; }
[[ ! -e ${WORK_DIR} && ! -L ${WORK_DIR} ]] || { echo "ERROR: staging directory already exists: ${WORK_DIR}" >&2; exit 1; }
for name in "${REPLACE_FILES[@]}"; do
  [[ -f ${FINAL_ROOT}/${name} && ! -L ${FINAL_ROOT}/${name} ]] || { echo "ERROR: invalid approved replacement target: ${FINAL_ROOT}/${name}" >&2; exit 1; }
done
mkdir -- "${WORK_DIR}"

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

python "${SCRIPT}" --root /data/szhao_data/03_xijun --out "${WORK_DIR}"
[[ $(cat "${WORK_DIR}/PLOT_COMPLETE") == PASS ]] || { echo "ERROR: Figure 4 completion marker missing" >&2; exit 1; }
sha256sum "${SCRIPT}" "${WORKFLOW_ROOT}/run_figure4_cnn_patterns.sbatch" > "${WORK_DIR}/source_code.sha256"
for name in "${REPLACE_FILES[@]}"; do
  [[ -s ${WORK_DIR}/${name} && ! -L ${WORK_DIR}/${name} ]] || { echo "ERROR: staged Figure 4 asset missing: ${name}" >&2; exit 1; }
done
for name in "${REPLACE_FILES[@]}"; do
  rm -f -- "${FINAL_ROOT}/${name}"
  mv "${WORK_DIR}/${name}" "${FINAL_ROOT}/${name}"
done
rmdir -- "${WORK_DIR}"
