#!/usr/bin/env bash
#SBATCH --job-name=bact_ctx3
#SBATCH --partition=bio
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/home/szhao/log/codex_jobs/gene_structure_pausing_three_context_v2_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/gene_structure_pausing_three_context_v2_%j.err

set -eo pipefail
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai
set -u

python /data/szhao_data/03_Bacterial/scripts/codex_gene_structure_pausing_three_context_v1.py
