#!/bin/bash
#SBATCH --job-name=bact_cnn_matplot3
#SBATCH --partition=bio
#SBATCH --time=00:20:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=2
#SBATCH --output=/home/szhao/log/codex_jobs/bact_cnn_matplot3_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bact_cnn_matplot3_%j.err

set -eo pipefail
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

figure_root=/data/szhao_data/03_Bacterial/species/bsubtilis/results/cross_species_prediction/cnn_within_cross_matrix_mean_score_v1/figures
final="${figure_root}/matrix_v3"
work="${figure_root}/matrix_v3.work_${SLURM_JOB_ID}"
python /data/szhao_data/03_Bacterial/species/bsubtilis/scripts/bacterial_plot_cnn_within_cross_matrix_mean_score_v3.py \
  --workdir "${work}" \
  --final-outdir "${final}"
