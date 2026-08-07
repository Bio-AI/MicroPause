#!/bin/bash
#SBATCH --job-name=bact_grp_boot
#SBATCH --partition=bio
#SBATCH --time=02:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=/home/szhao/log/codex_jobs/bact_grp_boot_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bact_grp_boot_%j.err

set -eo pipefail
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

root=/data/szhao_data/03_Bacterial/species/bsubtilis/results/cross_species_feature_transfer/full_10groups_plus_controls_rf_lr_v3
final="${root}/summary_block_bootstrap_v1"
work="${final}.work_${SLURM_JOB_ID}"
python /data/szhao_data/03_Bacterial/species/bsubtilis/scripts/bacterial_summarize_feature_group_transfer_bootstrap_v3.py \
  --workdir "${work}" \
  --final-outdir "${final}"
