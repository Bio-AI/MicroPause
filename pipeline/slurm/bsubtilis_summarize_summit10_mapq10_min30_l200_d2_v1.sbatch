#!/usr/bin/env bash
#SBATCH --job-name=bsub_sum10_sum_v1
#SBATCH --partition=bio
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_sum10_sum_v1_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_sum10_sum_v1_%j.err

set -euo pipefail

PROJECT=/data/szhao_data/03_Bacterial/species/bsubtilis
EXPECTED=/data/szhao_data/03_Bacterial/species/bsubtilis

[[ "$(readlink -f -- "${PROJECT}")" == "${EXPECTED}" ]] || {
    echo "ERROR: unexpected project path" >&2
    exit 1
}

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan

echo "Start: $(date --iso-8601=seconds)"
echo "Host: $(hostname)"
python "${PROJECT}/scripts/bsubtilis_summarize_summit10_mapq10_min30_l200_d2_v1.py"
echo "Finish: $(date --iso-8601=seconds)"
