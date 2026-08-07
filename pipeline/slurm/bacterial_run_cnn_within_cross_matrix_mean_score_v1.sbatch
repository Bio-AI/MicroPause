#!/bin/bash
#SBATCH --job-name=bact_cnn_matrix
#SBATCH --partition=bio
#SBATCH --time=01:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=/home/szhao/log/codex_jobs/bact_cnn_matrix_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bact_cnn_matrix_%j.err

set -eo pipefail
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

final=/data/szhao_data/03_Bacterial/species/bsubtilis/results/cross_species_prediction/cnn_within_cross_matrix_mean_score_v1
work="${final}.work_${SLURM_JOB_ID}"
python /data/szhao_data/03_Bacterial/species/bsubtilis/scripts/bacterial_cnn_within_cross_matrix_mean_score_v1.py \
  --workdir "${work}" \
  --final-outdir "${final}"
