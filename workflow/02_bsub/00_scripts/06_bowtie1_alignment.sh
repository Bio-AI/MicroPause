#!/usr/bin/env bash
#SBATCH --job-name=bsub_bowtie1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=workflow/02_bsub/00_logs/06_bowtie1_alignment_%j.log

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/02_bsub/00_scripts/06_bowtie1_alignment.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

ROOT="$MICROPAUSE_ROOT/workflow/02_bsub"

IN="$ROOT/03_trimmed_fastq"
OUT="$ROOT/05_alignment"

INDEX="$ROOT/00_reference/bowtie1_index/Bsubtilis_168_NC_000964.3"

BOWTIE="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin/bowtie"
SAMTOOLS="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin/samtools"

THREADS="${SLURM_CPUS_PER_TASK:-8}"

SAMPLES=(
    SRR10987372
    SRR10987373
    SRR10987374
)

mkdir -p "$OUT"

echo "============================================================"
echo "05_zanting - B. subtilis"
echo "Step 06: Bowtie1 alignment"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "Threads: $THREADS"
echo "============================================================"

echo
echo "===== Software ====="

if [[ ! -x "$BOWTIE" ]]; then
    echo "ERROR: bowtie not found:"
    echo "$BOWTIE"
    exit 1
fi

if [[ ! -x "$SAMTOOLS" ]]; then
    echo "ERROR: samtools not found:"
    echo "$SAMTOOLS"
    exit 1
fi

"$BOWTIE" --version | head -1
"$SAMTOOLS" --version | head -1

echo
echo "===== Bowtie1 index validation ====="

for suffix in \
    1.ebwt \
    2.ebwt \
    3.ebwt \
    4.ebwt \
    rev.1.ebwt \
    rev.2.ebwt
do
    f="${INDEX}.${suffix}"

    if [[ ! -s "$f" ]]; then
        echo "ERROR: Missing or empty Bowtie1 index:"
        echo "$f"
        exit 1
    fi

    echo "OK: $f"
done

echo
echo "===== Input FASTQ validation ====="

for acc in "${SAMPLES[@]}"; do
    fastq="$IN/${acc}.trimmed.fastq.gz"

    if [[ ! -s "$fastq" ]]; then
        echo "ERROR: Missing or empty FASTQ:"
        echo "$fastq"
        exit 1
    fi

    echo "OK: $fastq"
done

SUMMARY="$OUT/alignment_summary.tsv"

printf "sample\tinput_reads\tmapped_unique_reads\tunique_mapping_rate_percent\n" \
    > "$SUMMARY"

for acc in "${SAMPLES[@]}"; do

    FASTQ="$IN/${acc}.trimmed.fastq.gz"
    BAM="$OUT/${acc}.sorted.bam"

    echo
    echo "============================================================"
    echo "Sample: $acc"
    echo "============================================================"

    INPUT_READS=$(
        gzip -cd "$FASTQ" |
        awk '
        END {
            if (NR % 4 != 0) {
                exit 2
            }
            print NR / 4
        }'
    )

    echo "Input reads: $INPUT_READS"

    rm -f "$BAM" "${BAM}.bai"

    echo
    echo "Bowtie1 parameters:"
    echo "--best --strata -v 1 -m 1"

    "$BOWTIE" \
        -q \
        -S \
        -p "$THREADS" \
        --best \
        --strata \
        -v 1 \
        -m 1 \
        "$INDEX" \
        "$FASTQ" \
    | "$SAMTOOLS" view \
        -@ "$THREADS" \
        -b \
        - \
    | "$SAMTOOLS" sort \
        -@ "$THREADS" \
        -o "$BAM" \
        -

    echo
    echo "===== BAM validation ====="

    "$SAMTOOLS" quickcheck -v "$BAM"

    "$SAMTOOLS" index \
        -@ "$THREADS" \
        "$BAM"

    if [[ ! -s "${BAM}.bai" ]]; then
        echo "ERROR: BAM index was not created"
        exit 1
    fi

    echo
    echo "BAM reference header:"

    "$SAMTOOLS" view -H "$BAM" |
        grep '^@SQ'

    if ! "$SAMTOOLS" view -H "$BAM" |
        grep -q $'SN:NC_000964.3\tLN:4215606'; then

        echo "ERROR: Unexpected BAM reference header"
        exit 1
    fi

    echo
    echo "samtools flagstat:"
    "$SAMTOOLS" flagstat \
        -@ "$THREADS" \
        "$BAM"

    MAPPED_READS=$(
        "$SAMTOOLS" view \
            -@ "$THREADS" \
            -c \
            -F 4 \
            "$BAM"
    )

    MAPPING_RATE=$(
        awk \
            -v mapped="$MAPPED_READS" \
            -v total="$INPUT_READS" \
            'BEGIN {
                if (total > 0) {
                    printf "%.4f", mapped / total * 100
                } else {
                    printf "NA"
                }
            }'
    )

    printf "%s\t%s\t%s\t%s\n" \
        "$acc" \
        "$INPUT_READS" \
        "$MAPPED_READS" \
        "$MAPPING_RATE" \
        >> "$SUMMARY"

    echo
    echo "Unique mapped reads: $MAPPED_READS"
    echo "Unique mapping rate: ${MAPPING_RATE}%"

    echo
    echo "Output:"
    ls -lh "$BAM" "${BAM}.bai"

    echo
    echo "Completed: $acc"

done

echo
echo "============================================================"
echo "Final alignment summary"
echo "============================================================"

column -t -s $'\t' "$SUMMARY" || cat "$SUMMARY"

echo
echo "===== Final output files ====="

find "$OUT" \
    -maxdepth 1 \
    -type f \
    -printf '%f\t%s bytes\n' \
    | sort

echo
echo "============================================================"
echo "STEP 06 ALIGNMENT COMPLETED"
echo "End time: $(date)"
echo "============================================================"
