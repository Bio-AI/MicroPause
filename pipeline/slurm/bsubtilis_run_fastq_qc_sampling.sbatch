#!/bin/bash
#SBATCH --job-name=bsub_qc_raw
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --array=1-4
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_qc_raw_%A_%a.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_qc_raw_%A_%a.err

set -euo pipefail

PROJECT=/data/szhao_data/03_Bacterial/species/bsubtilis
SAMPLE_TABLE=${PROJECT}/metadata/bsubtilis_wt_samples.tsv
MAX_READS=2000000

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan

mkdir -p "${PROJECT}/qc/subsample" "${PROJECT}/qc/adapter_enrichment" "${PROJECT}/qc/fastqc_subsample" /home/szhao/log/codex_jobs

SAMPLE=$(awk -v n="${SLURM_ARRAY_TASK_ID}" 'BEGIN{FS="\t"} NR==n+1 {print $1}' "${SAMPLE_TABLE}")
if [ -z "${SAMPLE}" ]; then
    echo "ERROR: no sample for SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
    exit 1
fi

FASTQ=${PROJECT}/fastq/${SAMPLE}/${SAMPLE}.fastq.gz
OUTDIR=${PROJECT}/qc/adapter_enrichment/${SAMPLE}
SUBFASTQ=${PROJECT}/qc/subsample/${SAMPLE}.first2M.fastq.gz

if [ ! -s "${FASTQ}" ]; then
    echo "ERROR: missing FASTQ ${FASTQ}" >&2
    exit 1
fi

echo "Start raw FASTQ QC sampling: $(date)"
echo "Sample: ${SAMPLE}"
echo "FASTQ: ${FASTQ}"
echo "MAX_READS: ${MAX_READS}"

python "${PROJECT}/scripts/bsubtilis_fastq_adapter_stats.py" \
    --sample "${SAMPLE}" \
    --fastq "${FASTQ}" \
    --outdir "${OUTDIR}" \
    --subsample-fastq "${SUBFASTQ}" \
    --max-reads "${MAX_READS}"

fastqc --threads "${SLURM_CPUS_PER_TASK}" --outdir "${PROJECT}/qc/fastqc_subsample" "${SUBFASTQ}"

echo "Finished raw FASTQ QC sampling: $(date)"
