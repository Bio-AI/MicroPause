#!/bin/bash
#SBATCH --job-name=pcr_dup_diag2
#SBATCH --output=/home/szhao/log/codex_jobs/pcr_dup_diag2_%j.log
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=2

set -eo pipefail

mkdir -p /home/szhao/log/codex_jobs
cd /data/szhao_data/03_Bacterial

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

echo "Starting PCR-duplicate / GC confound diagnostic: $(date)"
echo "host: $(hostname)"
echo "conda_prefix: ${CONDA_PREFIX}"
python3 -c "import pandas, numpy, scipy, matplotlib; print('pandas',pandas.__version__,'numpy',numpy.__version__,'scipy',scipy.__version__)"

python3 scripts/analyze_pcr_dup_gc_confound_ecoli.py

echo "Finished: $(date)"
