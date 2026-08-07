#!/bin/bash
#SBATCH --job-name=bsub_dl
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --array=1-4
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_dl_%A_%a.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_dl_%A_%a.err

set -euo pipefail

PROJECT=/data/szhao_data/03_Bacterial/species/bsubtilis
SAMPLE_TABLE=${PROJECT}/metadata/bsubtilis_wt_samples.tsv

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan

mkdir -p "${PROJECT}/raw_sra" "${PROJECT}/fastq" "${PROJECT}/logs" /home/szhao/log/codex_jobs

SAMPLE=$(awk -v n="${SLURM_ARRAY_TASK_ID}" 'BEGIN{FS="\t"} NR==n+1 {print $1}' "${SAMPLE_TABLE}")
if [ -z "${SAMPLE}" ]; then
    echo "ERROR: no sample for SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
    exit 1
fi

SRA_DIR=${PROJECT}/raw_sra/${SAMPLE}
FASTQ_DIR=${PROJECT}/fastq/${SAMPLE}
TMPDIR=${PROJECT}/tmp/${SAMPLE}_${SLURM_JOB_ID}
LOG=${PROJECT}/logs/${SAMPLE}.download_fastq.log

mkdir -p "${SRA_DIR}" "${FASTQ_DIR}" "${TMPDIR}"
trap 'rm -rf "${TMPDIR}"' EXIT

{
    echo "Start download and FASTQ conversion: $(date)"
    echo "Sample: ${SAMPLE}"
    echo "Project: ${PROJECT}"
    echo "SRA_DIR: ${SRA_DIR}"
    echo "FASTQ_DIR: ${FASTQ_DIR}"
    echo "SLURM_JOB_ID: ${SLURM_JOB_ID}"
    echo "SLURM_ARRAY_TASK_ID: ${SLURM_ARRAY_TASK_ID}"
    echo
} > "${LOG}"

if ls "${FASTQ_DIR}/${SAMPLE}"*.fastq.gz >/dev/null 2>&1; then
    echo "FASTQ already exists for ${SAMPLE}; skip download." | tee -a "${LOG}"
    ls -lh "${FASTQ_DIR}" | tee -a "${LOG}"
    exit 0
fi

echo "Step 1: prefetch SRA" | tee -a "${LOG}"
prefetch "${SAMPLE}" -O "${SRA_DIR}" >> "${LOG}" 2>&1

if [ -f "${SRA_DIR}/${SAMPLE}/${SAMPLE}.sra" ]; then
    mv "${SRA_DIR}/${SAMPLE}/${SAMPLE}.sra" "${SRA_DIR}/${SAMPLE}.sra"
    rmdir "${SRA_DIR}/${SAMPLE}" || true
fi

SRA_FILE=${SRA_DIR}/${SAMPLE}.sra
if [ ! -s "${SRA_FILE}" ]; then
    echo "ERROR: missing SRA file ${SRA_FILE}" | tee -a "${LOG}" >&2
    exit 1
fi

echo "Step 2: fasterq-dump to raw FASTQ" | tee -a "${LOG}"
fasterq-dump "${SRA_FILE}" -O "${FASTQ_DIR}" -t "${TMPDIR}" -e "${SLURM_CPUS_PER_TASK}" --split-files >> "${LOG}" 2>&1

echo "Step 3: gzip raw FASTQ" | tee -a "${LOG}"
find "${FASTQ_DIR}" -maxdepth 1 -name "${SAMPLE}*.fastq" -print -exec pigz -p "${SLURM_CPUS_PER_TASK}" {} \; >> "${LOG}" 2>&1

echo "Final files:" >> "${LOG}"
ls -lh "${SRA_DIR}" "${FASTQ_DIR}" >> "${LOG}"
echo "Finished download and FASTQ conversion: $(date)" >> "${LOG}"
