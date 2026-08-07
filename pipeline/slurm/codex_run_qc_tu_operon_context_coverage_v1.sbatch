#!/usr/bin/env bash
#SBATCH --job-name=tu_context_covqc_v1
#SBATCH --partition=bio
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/home/szhao/log/codex_jobs/tu_context_covqc_v1_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/tu_context_covqc_v1_%j.err
set -euo pipefail
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan
python /data/szhao_data/03_Bacterial/scripts/codex_qc_tu_operon_context_coverage_v1.py
