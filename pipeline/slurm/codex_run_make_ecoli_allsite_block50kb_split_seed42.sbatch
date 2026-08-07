#!/bin/bash
#SBATCH --job-name=ecoli_split50
#SBATCH --output=/home/szhao/log/codex_jobs/ecoli_split50_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/ecoli_split50_%j.err
#SBATCH --time=00:30:00
#SBATCH --mem=2G
#SBATCH --cpus-per-task=1

set -eo pipefail

mkdir -p /home/szhao/log/codex_jobs
cd /data/szhao_data/03_Bacterial

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

echo "Starting E. coli all-site genomic block split: $(date)"
python /data/szhao_data/03_Bacterial/scripts/codex_make_ecoli_allsite_block50kb_split_seed42.py
echo "Finished E. coli all-site genomic block split: $(date)"
