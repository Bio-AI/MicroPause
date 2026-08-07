#!/bin/bash
#SBATCH --job-name=ecoli_ffmat2
#SBATCH --output=/home/szhao/log/codex_jobs/ecoli_ffmat2_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/ecoli_ffmat2_%j.err
#SBATCH --time=06:00:00
#SBATCH --mem=20G
#SBATCH --cpus-per-task=1

set -eo pipefail

mkdir -p /home/szhao/log/codex_jobs
cd /data/szhao_data/03_Bacterial

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate struct

echo "Starting E. coli full feature matrix v2 generation: $(date)"
python /data/szhao_data/03_Bacterial/scripts/codex_make_ecoli_full_feature_matrix_rf_v2.py
echo "Finished E. coli full feature matrix v2 generation: $(date)"
