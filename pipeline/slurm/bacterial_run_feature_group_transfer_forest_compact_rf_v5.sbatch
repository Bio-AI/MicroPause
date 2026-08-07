#!/bin/bash
#SBATCH --job-name=bact_rf_forest5
#SBATCH --partition=bio
#SBATCH --time=00:20:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=2
#SBATCH --output=/home/szhao/log/codex_jobs/bact_rf_forest5_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bact_rf_forest5_%j.err

set -eo pipefail
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

root=/data/szhao_data/03_Bacterial/species/bsubtilis/results/cross_species_feature_transfer/full_10groups_plus_controls_rf_lr_v3
final="${root}/figures/forest_compact_rf_v5"
work="${final}.work_${SLURM_JOB_ID}"
python /data/szhao_data/03_Bacterial/species/bsubtilis/scripts/bacterial_plot_feature_group_transfer_forest_compact_rf_v5.py \
  --workdir "${work}" \
  --output-dir "${final}"
