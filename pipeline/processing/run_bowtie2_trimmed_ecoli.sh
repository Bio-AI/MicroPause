#!/bin/bash
#SBATCH --job-name=ecoli_bowtie2
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -euo pipefail

PROJECT=/data/szhao_data/03_Bacterial
SAMPLE=$1
SAMPLE_DIR=${PROJECT}/${SAMPLE}

REF=${PROJECT}/ref/ecoli_MG1655_NC_000913.3
FASTQ=${SAMPLE_DIR}/${SAMPLE}.trimmed.fastq.gz
BAM=${SAMPLE_DIR}/${SAMPLE}.trimmed.sorted.bam
LOG=${SAMPLE_DIR}/${SAMPLE}.trimmed.bowtie2.log

TMPDIR=${SAMPLE_DIR}/tmp_bowtie2_${SLURM_JOB_ID}
mkdir -p ${TMPDIR}
trap "rm -rf ${TMPDIR}" EXIT

echo "Start bowtie2 mapping trimmed FASTQ: $(date)" > ${LOG}
echo "Sample: ${SAMPLE}" >> ${LOG}
echo "Input FASTQ: ${FASTQ}" >> ${LOG}
echo "Reference: ${REF}" >> ${LOG}

bowtie2 \
  --very-sensitive \
  -p ${SLURM_CPUS_PER_TASK} \
  -x ${REF} \
  -U ${FASTQ} 2>> ${LOG} \
| samtools view -bS - \
| samtools sort -@ ${SLURM_CPUS_PER_TASK} -T ${TMPDIR}/${SAMPLE} -o ${BAM}

samtools index ${BAM}

samtools flagstat ${BAM} >> ${LOG}

echo "Finished bowtie2 mapping trimmed FASTQ: $(date)" >> ${LOG}
