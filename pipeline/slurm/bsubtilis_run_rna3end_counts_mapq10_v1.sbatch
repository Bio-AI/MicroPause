#!/usr/bin/env bash
#SBATCH --job-name=bsub_rna3_mq10_v1
#SBATCH --partition=bio
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --array=1-4
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_rna3_mq10_v1_%A_%a.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_rna3_mq10_v1_%A_%a.err

set -euo pipefail

PROJECT=/data/szhao_data/03_Bacterial/species/bsubtilis
EXPECTED=/data/szhao_data/03_Bacterial/species/bsubtilis
OUTDIR=${PROJECT}/signals/rna3end_counts_mapq10_v1

[[ "$(readlink -f -- "${PROJECT}")" == "${EXPECTED}" ]] || {
    echo "ERROR: unexpected project path" >&2
    exit 1
}

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan

command -v python
command -v samtools
python --version
samtools --version | head -n 2

mkdir -p "${OUTDIR}" /home/szhao/log/codex_jobs

SAMPLES=(SRR1232437 SRR10987372 SRR10987373 SRR10987374)
SAMPLE=${SAMPLES[$((SLURM_ARRAY_TASK_ID - 1))]}

echo "Start: $(date --iso-8601=seconds)"
echo "Host: $(hostname)"
echo "Sample: ${SAMPLE}"
echo "Filter: samtools view -F 2308 -q 10"
echo "Orientation: BAM reverse -> RNA plus at alignment end; BAM forward -> RNA minus at alignment start"

python "${PROJECT}/scripts/bsubtilis_extract_rna3end_counts_mapq10_v1.py" "${SAMPLE}"

echo "Finish: $(date --iso-8601=seconds)"
