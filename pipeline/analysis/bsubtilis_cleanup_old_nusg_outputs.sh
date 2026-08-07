#!/bin/bash
set -euo pipefail

PROJECT=/data/szhao_data/03_Bacterial/species/bsubtilis

case "${PROJECT}" in
    /data/szhao_data/03_Bacterial/species/bsubtilis) ;;
    *) echo "ERROR: unexpected project path ${PROJECT}" >&2; exit 1 ;;
esac

echo "Cleanup old incorrect NusG trimmed outputs under: ${PROJECT}"
echo "Raw SRA/FASTQ and SRR1232437 are not touched."

for SAMPLE in SRR10987372 SRR10987373 SRR10987374; do
    echo "===== ${SAMPLE} ====="
    TARGETS=(
        "${PROJECT}/trimmed/${SAMPLE}"
        "${PROJECT}/alignments/trimmed/${SAMPLE}.trimmed.sorted.bam"
        "${PROJECT}/alignments/trimmed/${SAMPLE}.trimmed.sorted.bam.bai"
        "${PROJECT}/alignments/trimmed/${SAMPLE}.trimmed.sorted.bam.flagstat.txt"
        "${PROJECT}/alignments/trimmed/${SAMPLE}.trimmed.bowtie2.log"
        "${PROJECT}/logs/${SAMPLE}.cutadapt.log"
    )

    for TARGET in "${TARGETS[@]}"; do
        case "${TARGET}" in
            "${PROJECT}"/*) ;;
            *) echo "ERROR: refuse unsafe target ${TARGET}" >&2; exit 1 ;;
        esac

        if [ -e "${TARGET}" ]; then
            echo "Removing ${TARGET}"
            rm -rf -- "${TARGET}"
        else
            echo "Skip missing ${TARGET}"
        fi
    done
done

echo "Cleanup finished."
