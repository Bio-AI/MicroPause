#!/bin/bash
#SBATCH --job-name=bsub_model_fig_v1
#SBATCH --time=01:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_model_fig_v1_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_model_fig_v1_%j.err

set -eo pipefail

BASE=/data/szhao_data/03_Bacterial/species/bsubtilis
SCRIPT="${BASE}/scripts/bsubtilis_summarize_and_plot_rf_lr_cnn_strict500_v1.py"
SUMMARY_FINAL="${BASE}/results/model_cnn/seqonly201_strict500_seeds42_1_2_summary_v1"
FIGURE_FINAL="${BASE}/results/model_comparison/rf_lr_cnn_strict500_seed42_cnn3seeds_v1"
SUMMARY_WORK="${SUMMARY_FINAL}.work_${SLURM_JOB_ID}"
FIGURE_WORK="${FIGURE_FINAL}.work_${SLURM_JOB_ID}"

test -f "${SCRIPT}"
test ! -L "${SCRIPT}"
test ! -e "${SUMMARY_WORK}"
test ! -e "${SUMMARY_FINAL}"
test ! -e "${FIGURE_WORK}"
test ! -e "${FIGURE_FINAL}"
mkdir -p "${BASE}/results/model_cnn" "${BASE}/results/model_comparison"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

python -u "${SCRIPT}" \
  --summary-work "${SUMMARY_WORK}" \
  --summary-final "${SUMMARY_FINAL}" \
  --figure-work "${FIGURE_WORK}" \
  --figure-final "${FIGURE_FINAL}"
