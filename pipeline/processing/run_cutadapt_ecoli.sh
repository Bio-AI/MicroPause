#!/bin/bash
#SBATCH --job-name=ecoli_cutadapt
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -euo pipefail

PROJECT=/data/szhao_data/03_Bacterial
SAMPLE=$1
SAMPLE_DIR=${PROJECT}/${SAMPLE}

if [ -f ${SAMPLE_DIR}/${SAMPLE}.fastq.gz ]; then
    IN=${SAMPLE_DIR}/${SAMPLE}.fastq.gz
elif [ -f ${SAMPLE_DIR}/${SAMPLE}_1.fastq.gz ]; then
    IN=${SAMPLE_DIR}/${SAMPLE}_1.fastq.gz
else
    echo "ERROR: cannot find FASTQ for ${SAMPLE}" >&2
    exit 1
fi

OUT=${SAMPLE_DIR}/${SAMPLE}.trimmed.fastq.gz
LOG=${SAMPLE_DIR}/${SAMPLE}.cutadapt.log

echo "Start cutadapt: $(date)" > ${LOG}
echo "Sample: ${SAMPLE}" >> ${LOG}
echo "Input FASTQ: ${IN}" >> ${LOG}
echo "Output FASTQ: ${OUT}" >> ${LOG}
echo "Adapter rule: trim 5prime fixed sequence + 3prime Illumina/adapters, max 2 rounds" >> ${LOG}

cutadapt \
  -j ${SLURM_CPUS_PER_TASK} \
  -n 2 \
  -g NCCGACGATCATTGATGGTGCCTACAG \
  -a AGATCGGAAGAGCACACGTCTGAACTCCA \
  -a TCGTATGCCGTCTTCTGCTTG \
  -a ATCGTATGCCGTCTTCTGCTTG \
  -O 8 \
  -m 18 \
  -o ${OUT} \
  ${IN} >> ${LOG} 2>&1

echo "Finished cutadapt: $(date)" >> ${LOG}
