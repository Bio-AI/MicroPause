#!/bin/bash
#SBATCH --job-name=ecoli_cnn201_sum
#SBATCH --time=00:20:00
#SBATCH --mem=2G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/ecoli_cnn201_summary_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/ecoli_cnn201_summary_%j.err

set -eo pipefail

cd /data/szhao_data/03_Bacterial

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

python -u scripts/codex_summarize_cnn201_strict500_seeds42_1_2_v1.py
