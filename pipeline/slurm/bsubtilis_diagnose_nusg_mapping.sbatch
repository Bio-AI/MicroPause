#!/bin/bash
#SBATCH --job-name=bsub_diag
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_diag_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_diag_%j.err

set -euo pipefail

PROJECT=/data/szhao_data/03_Bacterial/species/bsubtilis
REF_PREFIX=${PROJECT}/ref/bsubtilis_168_NC_000964.3
OUTDIR=${PROJECT}/qc/mapping_diagnostic
NREADS=200000

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan

mkdir -p "${OUTDIR}" /home/szhao/log/codex_jobs

echo "Start NusG mapping diagnostic: $(date)"
echo "Project: ${PROJECT}"
echo "Reference prefix: ${REF_PREFIX}"
echo "Reads per sample: ${NREADS}"
echo

for SAMPLE in SRR10987372 SRR10987373 SRR10987374; do
    TRIM3_FASTQ=${PROJECT}/trimmed/${SAMPLE}/${SAMPLE}.trimmed.fastq.gz
    SUBSET=${OUTDIR}/${SAMPLE}.trim3.first${NREADS}.fastq

    echo "===== ${SAMPLE} ====="
    if [ ! -s "${TRIM3_FASTQ}" ]; then
        echo "ERROR: missing ${TRIM3_FASTQ}" >&2
        exit 1
    fi

    if [ ! -s "${SUBSET}" ]; then
        zcat "${TRIM3_FASTQ}" | awk -v max_lines="$((NREADS * 4))" 'NR <= max_lines {print}' > "${SUBSET}"
    fi

    for CUT5 in 0 5 6 7 8; do
        TEST_FASTQ=${OUTDIR}/${SAMPLE}.trim3_cut5_${CUT5}.min12.first${NREADS}.fastq
        LOG_LOCAL=${OUTDIR}/${SAMPLE}.trim3_cut5_${CUT5}.local_L10.log
        LOG_E2E=${OUTDIR}/${SAMPLE}.trim3_cut5_${CUT5}.e2e_L10.log

        awk -v cut="${CUT5}" -v min_len=12 '
            NR % 4 == 1 {h=$0}
            NR % 4 == 2 {s=substr($0, cut + 1)}
            NR % 4 == 3 {p=$0}
            NR % 4 == 0 {
                q=substr($0, cut + 1)
                if (length(s) >= min_len) {
                    print h
                    print s
                    print p
                    print q
                }
            }
        ' "${SUBSET}" > "${TEST_FASTQ}"

        READ_COUNT=$(awk 'END {print NR / 4}' "${TEST_FASTQ}")
        echo "CUT5=${CUT5}; reads_after_min12=${READ_COUNT}"

        bowtie2 \
            --local \
            -D 20 -R 3 -N 1 -L 10 -i S,1,0.50 \
            -p "${SLURM_CPUS_PER_TASK}" \
            -x "${REF_PREFIX}" \
            -U "${TEST_FASTQ}" \
            -S /dev/null \
            2> "${LOG_LOCAL}"

        bowtie2 \
            --end-to-end \
            -D 20 -R 3 -N 1 -L 10 -i S,1,0.50 \
            -p "${SLURM_CPUS_PER_TASK}" \
            -x "${REF_PREFIX}" \
            -U "${TEST_FASTQ}" \
            -S /dev/null \
            2> "${LOG_E2E}"

        printf "local_L10: "
        grep "overall alignment rate" "${LOG_LOCAL}"
        printf "e2e_L10: "
        grep "overall alignment rate" "${LOG_E2E}"
    done
    echo
done

echo "Finished NusG mapping diagnostic: $(date)"
