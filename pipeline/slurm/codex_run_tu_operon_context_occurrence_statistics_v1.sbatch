#!/usr/bin/env bash
#SBATCH --job-name=tu_context_stats_v1
#SBATCH --partition=bio
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=/home/szhao/log/codex_jobs/tu_context_stats_v1_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/tu_context_stats_v1_%j.err
set -euo pipefail
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan
python /data/szhao_data/03_Bacterial/scripts/codex_tu_operon_context_occurrence_statistics_v1.py
