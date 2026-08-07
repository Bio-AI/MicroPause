#!/usr/bin/env bash
#SBATCH --job-name=rf_top10_fig
#SBATCH --partition=bio
#SBATCH --time=00:10:00
#SBATCH --mem=2G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/rf_top10_fig_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/rf_top10_fig_%j.err

set -eo pipefail

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

python /data/szhao_data/03_Bacterial/scripts/codex_plot_top10_individual_permutation_strict500_rf_v4.py \
  --summary /data/szhao_data/03_Bacterial/results/model_rf/full_feature_rf_v2_dnashape_seed42_strict500/individual_permutation_valscreen_testconfirm_v1/test_top10_individual_features.tsv \
  --repeats /data/szhao_data/03_Bacterial/results/model_rf/full_feature_rf_v2_dnashape_seed42_strict500/individual_permutation_valscreen_testconfirm_v1/test_top20_individual_permutation_repeats.tsv \
  --outdir /data/szhao_data/03_Bacterial/results/model_rf/full_feature_rf_v2_dnashape_seed42_strict500/individual_permutation_valscreen_testconfirm_v1/figure_top10_individual_v4
