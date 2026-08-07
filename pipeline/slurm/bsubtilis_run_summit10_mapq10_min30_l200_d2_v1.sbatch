#!/usr/bin/env bash
#SBATCH --job-name=bsub_summit10_v1
#SBATCH --partition=bio
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --array=1-4
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_summit10_v1_%A_%a.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_summit10_v1_%A_%a.err

set -euo pipefail

PROJECT=/data/szhao_data/03_Bacterial/species/bsubtilis
EXPECTED=/data/szhao_data/03_Bacterial/species/bsubtilis
OUTBASE=${PROJECT}/results/summit10_mapq10_min30_l200_d2_v1

[[ "$(readlink -f -- "${PROJECT}")" == "${EXPECTED}" ]] || {
    echo "ERROR: unexpected project path" >&2
    exit 1
}

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan
command -v python
python --version

mkdir -p "${OUTBASE}/per_sample_bed" "${OUTBASE}/per_sample_qc" /home/szhao/log/codex_jobs

SAMPLES=(SRR1232437 SRR10987372 SRR10987373 SRR10987374)
SAMPLE=${SAMPLES[$((SLURM_ARRAY_TASK_ID - 1))]}

echo "Start: $(date --iso-8601=seconds)"
echo "Host: $(hostname)"
echo "Sample: ${SAMPLE}"
echo "Scope: per-cluster summit and summit +/-10 bp BED only; no multiinter"

python "${PROJECT}/scripts/bsubtilis_make_summit10_mapq10_min30_l200_d2_v1.py" "${SAMPLE}"

echo "Finish: $(date --iso-8601=seconds)"
