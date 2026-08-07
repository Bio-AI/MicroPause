#!/bin/bash
#SBATCH --job-name=bsub_nusg6
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=1-3
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_nusg6_%A_%a.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_nusg6_%A_%a.err

set -euo pipefail

PROJECT=/data/szhao_data/03_Bacterial/species/bsubtilis
REF_PREFIX=${PROJECT}/ref/bsubtilis_168_NC_000964.3
ADAPTER=AGATCGGAAGAGCACACGTCTGAACTCCA
CUT5=6
MIN_LEN=12

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan

mkdir -p \
    "${PROJECT}/trimmed" \
    "${PROJECT}/alignments/trimmed" \
    "${PROJECT}/logs" \
    "${PROJECT}/tmp" \
    /home/szhao/log/codex_jobs

case "${SLURM_ARRAY_TASK_ID}" in
    1) SAMPLE=SRR10987372 ;;
    2) SAMPLE=SRR10987373 ;;
    3) SAMPLE=SRR10987374 ;;
    *) echo "ERROR: unsupported task id ${SLURM_ARRAY_TASK_ID}" >&2; exit 1 ;;
esac

RAW_FASTQ=${PROJECT}/fastq/${SAMPLE}/${SAMPLE}.fastq.gz
TRIM_DIR=${PROJECT}/trimmed/${SAMPLE}
TRIM_FASTQ=${TRIM_DIR}/${SAMPLE}.trimmed.fastq.gz
CUTADAPT_LOG=${PROJECT}/logs/${SAMPLE}.cutadapt.log
TRIM_MAP_LOG=${PROJECT}/alignments/trimmed/${SAMPLE}.trimmed.bowtie2.log
TRIM_BAM=${PROJECT}/alignments/trimmed/${SAMPLE}.trimmed.sorted.bam
TMPDIR=${PROJECT}/tmp/${SAMPLE}_${SLURM_JOB_ID}

mkdir -p "${TRIM_DIR}" "${TMPDIR}"
trap 'case "${TMPDIR}" in "${PROJECT}"/tmp/*) rm -rf "${TMPDIR}" ;; *) echo "Refuse to remove unsafe TMPDIR ${TMPDIR}" >&2 ;; esac' EXIT

if [ ! -s "${RAW_FASTQ}" ]; then
    echo "ERROR: missing raw FASTQ ${RAW_FASTQ}" >&2
    exit 1
fi

if [ ! -s "${REF_PREFIX}.1.bt2" ]; then
    echo "ERROR: missing bowtie2 index ${REF_PREFIX}.1.bt2" >&2
    exit 1
fi

echo "Start NusG WT formal retrim and mapping: $(date)"
echo "Sample: ${SAMPLE}"
echo "Raw FASTQ: ${RAW_FASTQ}"
echo "Trimmed FASTQ: ${TRIM_FASTQ}"
echo "Cutadapt: 5prime fixed trim ${CUT5} nt, 3prime adapter ${ADAPTER}, min length ${MIN_LEN}"
echo "Bowtie2: end-to-end, short-read seed -N 1 -L 10"

cutadapt \
    -j "${SLURM_CPUS_PER_TASK}" \
    -u "${CUT5}" \
    -a "${ADAPTER}" \
    -n 2 \
    -O 8 \
    -m "${MIN_LEN}" \
    -o "${TRIM_FASTQ}" \
    "${RAW_FASTQ}" > "${CUTADAPT_LOG}" 2>&1

bowtie2 \
    --end-to-end \
    -D 20 -R 3 -N 1 -L 10 -i S,1,0.50 \
    -p "${SLURM_CPUS_PER_TASK}" \
    -x "${REF_PREFIX}" \
    -U "${TRIM_FASTQ}" \
    2> "${TRIM_MAP_LOG}" \
| samtools view -bS - \
| samtools sort -@ "${SLURM_CPUS_PER_TASK}" -T "${TMPDIR}/${SAMPLE}" -o "${TRIM_BAM}"

samtools index "${TRIM_BAM}"
samtools flagstat "${TRIM_BAM}" > "${TRIM_BAM}.flagstat.txt"

echo "Cutadapt summary:"
grep -E "Total reads processed|Reads with adapters|Reads that were too short|Reads written|Total basepairs processed|Total written" "${CUTADAPT_LOG}" || true
echo "Bowtie2 summary:"
grep "overall alignment rate" "${TRIM_MAP_LOG}" || true
echo "Output files:"
ls -lh "${TRIM_FASTQ}" "${TRIM_BAM}" "${TRIM_BAM}.bai" "${TRIM_BAM}.flagstat.txt"
echo "Finished NusG WT formal retrim and mapping: $(date)"
