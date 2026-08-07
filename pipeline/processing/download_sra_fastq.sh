#!/bin/bash
#SBATCH --job-name=download_sra_fastq
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -euo pipefail

PROJECT=/data/szhao_data/03_Bacterial
SAMPLE=$1
SAMPLE_DIR=${PROJECT}/${SAMPLE}
LOG=${SAMPLE_DIR}/${SAMPLE}.download_fastq.log

mkdir -p ${SAMPLE_DIR}
cd ${SAMPLE_DIR}

echo "Start download and FASTQ conversion: $(date)" > ${LOG}
echo "Sample: ${SAMPLE}" >> ${LOG}
echo "Working directory: ${SAMPLE_DIR}" >> ${LOG}

mkdir -p tmp
export TMPDIR=${SAMPLE_DIR}/tmp

echo "Step 1: prefetch SRA" >> ${LOG}
prefetch ${SAMPLE} -O . >> ${LOG} 2>&1

if [ -f ${SAMPLE}/${SAMPLE}.sra ]; then
    mv ${SAMPLE}/${SAMPLE}.sra .
    rmdir ${SAMPLE}
fi

echo "Step 2: fasterq-dump" >> ${LOG}
fasterq-dump ${SAMPLE}.sra -O . -t tmp -e ${SLURM_CPUS_PER_TASK} --split-files >> ${LOG} 2>&1

echo "Step 3: gzip FASTQ" >> ${LOG}
pigz -p ${SLURM_CPUS_PER_TASK} ${SAMPLE}*.fastq

rm -rf tmp

echo "Final files:" >> ${LOG}
ls -lh ${SAMPLE_DIR} >> ${LOG}

echo "Finished download and FASTQ conversion: $(date)" >> ${LOG}
