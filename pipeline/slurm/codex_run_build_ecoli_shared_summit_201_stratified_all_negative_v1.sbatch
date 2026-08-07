#!/bin/bash
#SBATCH --job-name=ecoli_s201_all
#SBATCH --output=/home/szhao/log/codex_jobs/ecoli_s201_all_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/ecoli_s201_all_%j.err
#SBATCH --time=06:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=1

set -eo pipefail

mkdir -p /home/szhao/log/codex_jobs
cd /data/szhao_data/03_Bacterial

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

echo "Starting E. coli shared-summit 201bp all-site stratified matched-negative data construction: $(date)"
python /data/szhao_data/03_Bacterial/scripts/codex_build_ecoli_shared_summit_201_stratified_all_negative_v1.py
echo "Finished E. coli shared-summit 201bp all-site stratified matched-negative data construction: $(date)"
