#!/usr/bin/env bash
# Re-render audited Figure 1 panels from frozen source tables.

#SBATCH --job-name=figure1_labels
#SBATCH --partition=bio
#SBATCH --time=00:10:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/figure1_labels_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/figure1_labels_%j.err

set -eo pipefail

PROJECT_ROOT=/data/szhao_data/03_xijun
WORKFLOW_ROOT=${PROJECT_ROOT}/03_workflow/07_figures
BUILD_SCRIPT=${WORKFLOW_ROOT}/build_figure1_source_data.py
PLOT_SCRIPT=${WORKFLOW_ROOT}/plot_figure1_pause_label_validation.py
FINAL_ROOT=${PROJECT_ROOT}/05_results/06_figure_source_data/figure1_pause_label_validation

for path in "${BUILD_SCRIPT}" "${PLOT_SCRIPT}"; do
    [[ -s ${path} && ! -L ${path} ]] || { echo "ERROR: invalid Figure 1 script: ${path}" >&2; exit 1; }
done
[[ -d ${FINAL_ROOT} && ! -L ${FINAL_ROOT} ]] || { echo "ERROR: missing or invalid Figure 1 output directory: ${FINAL_ROOT}" >&2; exit 1; }
for path in \
    "${FINAL_ROOT}/f1_1_shared_summit_workflow.png" \
    "${FINAL_ROOT}/f1_1_shared_summit_workflow.pdf" \
    "${FINAL_ROOT}/f1_4_external_sequence_validation.png" \
    "${FINAL_ROOT}/f1_4_external_sequence_validation.pdf"; do
    [[ -f ${path} && ! -L ${path} ]] || { echo "ERROR: expected audited Figure 1 asset missing or symlinked: ${path}" >&2; exit 1; }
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
python "${PLOT_SCRIPT}" --source-dir "${FINAL_ROOT}" --output-dir "${FINAL_ROOT}" --panels f1_1 --overwrite

[[ $(cat "${FINAL_ROOT}/PLOT_COMPLETE") == PASS ]] || { echo "ERROR: Figure 1 completion marker missing" >&2; exit 1; }
[[ $(find "${FINAL_ROOT}" -maxdepth 1 -type f -name '*.png' | wc -l) -eq 4 ]] || { echo "ERROR: expected four PNG panels" >&2; exit 1; }
[[ $(find "${FINAL_ROOT}" -maxdepth 1 -type f -name '*.pdf' | wc -l) -eq 4 ]] || { echo "ERROR: expected four PDF panels" >&2; exit 1; }

sha256sum "${BUILD_SCRIPT}" "${PLOT_SCRIPT}" "${WORKFLOW_ROOT}/run_figure1_pause_label_validation.sbatch" > "${FINAL_ROOT}/source_code.sha256"
echo "Output: ${FINAL_ROOT}"
echo "Finish: $(date --iso-8601=seconds)"
