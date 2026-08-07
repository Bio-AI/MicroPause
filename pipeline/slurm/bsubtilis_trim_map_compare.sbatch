#!/bin/bash
#SBATCH --job-name=bsub_trimmap
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --array=1-4
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_trimmap_%A_%a.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_trimmap_%A_%a.err

set -euo pipefail

PROJECT=/data/szhao_data/03_Bacterial/species/bsubtilis
SAMPLE_TABLE=${PROJECT}/metadata/bsubtilis_wt_samples.tsv
REF_PREFIX=${PROJECT}/ref/bsubtilis_168_NC_000964.3

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan

mkdir -p \
    "${PROJECT}/trimmed" \
    "${PROJECT}/alignments/raw_qc" \
    "${PROJECT}/alignments/trimmed" \
    "${PROJECT}/logs" \
    "${PROJECT}/tmp" \
    /home/szhao/log/codex_jobs

SAMPLE=$(awk -v n="${SLURM_ARRAY_TASK_ID}" 'BEGIN{FS="\t"} NR==n+1 {print $1}' "${SAMPLE_TABLE}")
if [ -z "${SAMPLE}" ]; then
    echo "ERROR: no sample for SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
    exit 1
fi

RAW_FASTQ=${PROJECT}/fastq/${SAMPLE}/${SAMPLE}.fastq.gz
TRIM_DIR=${PROJECT}/trimmed/${SAMPLE}
TRIM_FASTQ=${TRIM_DIR}/${SAMPLE}.trimmed.fastq.gz
CUTADAPT_LOG=${PROJECT}/logs/${SAMPLE}.cutadapt.log
RAW_MAP_LOG=${PROJECT}/alignments/raw_qc/${SAMPLE}.raw.bowtie2.log
TRIM_MAP_LOG=${PROJECT}/alignments/trimmed/${SAMPLE}.trimmed.bowtie2.log
TRIM_BAM=${PROJECT}/alignments/trimmed/${SAMPLE}.trimmed.sorted.bam
TMPDIR=${PROJECT}/tmp/${SAMPLE}_${SLURM_JOB_ID}

mkdir -p "${TRIM_DIR}" "${TMPDIR}"
trap 'rm -rf "${TMPDIR}"' EXIT

if [ ! -s "${RAW_FASTQ}" ]; then
    echo "ERROR: missing raw FASTQ ${RAW_FASTQ}" >&2
    exit 1
fi

if [ ! -s "${REF_PREFIX}.1.bt2" ]; then
    echo "ERROR: missing bowtie2 index ${REF_PREFIX}.1.bt2" >&2
    exit 1
fi

echo "Start trim and mapping comparison: $(date)"
echo "Sample: ${SAMPLE}"
echo "Raw FASTQ: ${RAW_FASTQ}"
echo "Trimmed FASTQ: ${TRIM_FASTQ}"
echo "Reference prefix: ${REF_PREFIX}"

if [ "${SAMPLE}" = "SRR1232437" ]; then
    ADAPTER_ARGS=(
        -a TCGTATGCCGTCTTCTGCTTG
        -a ATCGTATGCCGTCTTCTGCTTG
    )
else
    ADAPTER_ARGS=(
        -a AGATCGGAAGAGCACACGTCTGAACTCCA
    )
fi

echo "Step 1: cutadapt 3prime trimming"
cutadapt \
    -j "${SLURM_CPUS_PER_TASK}" \
    -n 2 \
    -O 8 \
    -m 18 \
    "${ADAPTER_ARGS[@]}" \
    -o "${TRIM_FASTQ}" \
    "${RAW_FASTQ}" > "${CUTADAPT_LOG}" 2>&1

echo "Step 2: raw FASTQ bowtie2 QC mapping"
bowtie2 \
    --very-sensitive \
    -p "${SLURM_CPUS_PER_TASK}" \
    -x "${REF_PREFIX}" \
    -U "${RAW_FASTQ}" \
    -S /dev/null \
    2> "${RAW_MAP_LOG}"

echo "Step 3: trimmed FASTQ bowtie2 mapping and sorted BAM"
bowtie2 \
    --very-sensitive \
    -p "${SLURM_CPUS_PER_TASK}" \
    -x "${REF_PREFIX}" \
    -U "${TRIM_FASTQ}" \
    2> "${TRIM_MAP_LOG}" \
| samtools view -bS - \
| samtools sort -@ "${SLURM_CPUS_PER_TASK}" -T "${TMPDIR}/${SAMPLE}" -o "${TRIM_BAM}"

samtools index "${TRIM_BAM}"
samtools flagstat "${TRIM_BAM}" > "${TRIM_BAM}.flagstat.txt"

echo "Output files:"
ls -lh "${TRIM_FASTQ}" "${TRIM_BAM}" "${TRIM_BAM}.bai"
echo "Finished trim and mapping comparison: $(date)"
