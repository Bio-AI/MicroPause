#!/usr/bin/env bash
#SBATCH --job-name=bsub_nusg_trim
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=workflow/02_bsub/00_logs/03_trim_nusg2020_%j.log
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/02_bsub/00_scripts/03_trim_nusg2020.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

ROOT="$MICROPAUSE_ROOT/workflow/02_bsub"

IN="$ROOT/01_raw_data/fastq"
OUT="$ROOT/03_trimmed_fastq"
TMP="$OUT/.tmp_nusg2020"

MINICONDA="$(conda info --base)"

source "$MINICONDA/etc/profile.d/conda.sh"
conda activate ruiyan

CUTADAPT="$(command -v cutadapt || true)"
CLUMPIFY="${MICROPAUSE_CLUMPIFY:-$(command -v clumpify.sh || true)}"

ADAPTER="GATCGGAAGAGCACACGTCTGAACTCCAGTCACATTACTCGATCTCGTATG"

SAMPLES=(
    SRR10987372
    SRR10987373
    SRR10987374
)

mkdir -p \
    "$OUT" \
    "$TMP"

cleanup() {
    rm -rf "$TMP"
}

trap cleanup EXIT


fastq_stats() {

    local fq="$1"

    gzip -dc "$fq" \
    | awk '
        NR % 4 == 2 {
            n++
            len=length($0)

            if (n == 1 || len < min)
                min=len

            if (n == 1 || len > max)
                max=len
        }

        END {
            if (NR % 4 != 0)
                exit 2

            if (n == 0)
                exit 3

            printf "%d\t%d\t%d\n", n, min, max
        }
    '
}


echo "============================================================"
echo "05_zanting - B. subtilis"
echo "Step 03: NusG2020 RNET-seq trimming"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "Threads: ${SLURM_CPUS_PER_TASK}"
echo "============================================================"

echo
echo "===== Software ====="

if [[ -z "$CUTADAPT" || ! -x "$CUTADAPT" ]]; then
    echo "ERROR: cutadapt not found"
    exit 1
fi

if [[ ! -x "$CLUMPIFY" ]]; then
    echo "ERROR: clumpify.sh not found:"
    echo "$CLUMPIFY"
    exit 1
fi

echo -n "cutadapt: "
"$CUTADAPT" --version

echo "clumpify: $CLUMPIFY"
echo "BBMap directory: $(dirname "$CLUMPIFY")"


echo
echo "===== Frozen trimming design ====="
echo "3-prime adapter: $ADAPTER"
echo "cutadapt error rate: 0.10"
echo "minimum adapter overlap: 3"
echo "pre-dedup retained length: 14-30 nt"
echo "dedup: exact full-read deduplication"
echo "Clumpify: dedupe=t subs=0"
echo "5-prime barcode removed after dedup: 6 nt"
echo "expected final insert length by design: 8-24 nt"


# ============================================================
# Input validation
# ============================================================

echo
echo "===== Input validation ====="

for acc in "${SAMPLES[@]}"; do

    RAW="$IN/${acc}.fastq.gz"

    if [[ ! -s "$RAW" ]]; then
        echo "ERROR: raw FASTQ missing:"
        echo "$RAW"
        exit 1
    fi

    gzip -t "$RAW"

    echo "OK:"
    ls -lh "$RAW"

done


shopt -s nullglob
raw_files=( "$IN"/*.fastq.gz )
shopt -u nullglob

if (( ${#raw_files[@]} != 3 )); then

    echo "ERROR:"
    echo "Expected exactly 3 formal raw FASTQ files."
    printf '%s\n' "${raw_files[@]}"
    exit 1

fi


# ============================================================
# Process each formal profile
# ============================================================

for acc in "${SAMPLES[@]}"; do

    echo
    echo "============================================================"
    echo "Processing sample: $acc"
    echo "============================================================"

    RAW="$IN/${acc}.fastq.gz"

    TRIM1="$TMP/${acc}.adapter_trimmed.fastq.gz"
    DEDUP="$TMP/${acc}.dedup.fastq.gz"
    FINAL_TMP="$TMP/${acc}.trimmed.fastq.gz"

    FINAL="$OUT/${acc}.trimmed.fastq.gz"


    rm -f \
        "$TRIM1" \
        "$DEDUP" \
        "$FINAL_TMP" \
        "$FINAL"


    echo
    echo "===== Raw FASTQ ====="

    raw_stats=(
        $(fastq_stats "$RAW")
    )

    echo "reads: ${raw_stats[0]}"
    echo "length range: ${raw_stats[1]}-${raw_stats[2]} nt"


    # ========================================================
    # Step 1
    # Remove 3' read-through adapter.
    #
    # Retain 14-30 nt after adapter trimming.
    # The 6-bp 5' barcode is still present here.
    # ========================================================

    echo
    echo "===== Step 1/3: adapter trimming + retain 14-30 nt ====="

    "$CUTADAPT" \
        -j "$SLURM_CPUS_PER_TASK" \
        -a "$ADAPTER" \
        -e 0.10 \
        -O 3 \
        -m 14 \
        -M 30 \
        -o "$TRIM1" \
        "$RAW"

    gzip -t "$TRIM1"

    trim1_stats=(
        $(fastq_stats "$TRIM1")
    )

    echo
    echo "After adapter/length filtering:"
    echo "reads: ${trim1_stats[0]}"
    echo "length range: ${trim1_stats[1]}-${trim1_stats[2]} nt"

    if (( trim1_stats[1] < 14 || trim1_stats[2] > 30 )); then
        echo "ERROR: Step 1 read length outside 14-30 nt"
        exit 1
    fi


    # ========================================================
    # Step 2
    # Exact deduplication while 6-bp barcode remains attached.
    # ========================================================

    echo
    echo "===== Step 2/3: exact-read deduplication ====="

    "$CLUMPIFY" \
        -Xmx24g \
        in="$TRIM1" \
        out="$DEDUP" \
        dedupe=t \
        subs=0 \
        overwrite=t

    gzip -t "$DEDUP"

    dedup_stats=(
        $(fastq_stats "$DEDUP")
    )

    echo
    echo "After exact deduplication:"
    echo "reads: ${dedup_stats[0]}"
    echo "length range: ${dedup_stats[1]}-${dedup_stats[2]} nt"

    if (( dedup_stats[0] > trim1_stats[0] )); then
        echo "ERROR: deduplication increased read count"
        exit 1
    fi

    if (( dedup_stats[1] < 14 || dedup_stats[2] > 30 )); then
        echo "ERROR: deduplicated read length outside 14-30 nt"
        exit 1
    fi


    # ========================================================
    # Step 3
    # Remove the 6-bp random barcode from the 5' end.
    #
    # 14-30 nt -> 8-24 nt.
    # ========================================================

    echo
    echo "===== Step 3/3: remove 5-prime 6-bp barcode ====="

    "$CUTADAPT" \
        -j "$SLURM_CPUS_PER_TASK" \
        -u 6 \
        -o "$FINAL_TMP" \
        "$DEDUP"

    gzip -t "$FINAL_TMP"

    final_stats=(
        $(fastq_stats "$FINAL_TMP")
    )

    echo
    echo "Final trimmed FASTQ:"
    echo "reads: ${final_stats[0]}"
    echo "length range: ${final_stats[1]}-${final_stats[2]} nt"


    # Removing sequence from each retained read
    # must not change the number of reads.

    if (( final_stats[0] != dedup_stats[0] )); then
        echo "ERROR:"
        echo "Read count changed during 6-bp barcode removal"
        echo "Before: ${dedup_stats[0]}"
        echo "After:  ${final_stats[0]}"
        exit 1
    fi


    if (( final_stats[1] < 8 || final_stats[2] > 24 )); then
        echo "ERROR:"
        echo "Final biological insert outside 8-24 nt"
        exit 1
    fi


    mv \
        "$FINAL_TMP" \
        "$FINAL"

    rm -f \
        "$TRIM1" \
        "$DEDUP"


    echo
    echo "Completed:"
    ls -lh "$FINAL"

done


# ============================================================
# Final audit
# ============================================================

echo
echo "============================================================"
echo "Final Step 03 audit"
echo "============================================================"


shopt -s nullglob
final_files=(
    "$OUT"/*.trimmed.fastq.gz
)
shopt -u nullglob


if (( ${#final_files[@]} != 3 )); then

    echo "ERROR:"
    echo "Expected exactly 3 final trimmed FASTQ files."

    printf '%s\n' \
        "${final_files[@]}"

    exit 1

fi


printf \
"sample\treads\tmin_length\tmax_length\tsha256\n"


for acc in "${SAMPLES[@]}"; do

    FINAL="$OUT/${acc}.trimmed.fastq.gz"

    if [[ ! -s "$FINAL" ]]; then
        echo "ERROR: missing final trimmed FASTQ:"
        echo "$FINAL"
        exit 1
    fi

    gzip -t "$FINAL"

    stats=(
        $(fastq_stats "$FINAL")
    )

    sha=$(
        sha256sum "$FINAL" \
        | awk '{print $1}'
    )

    printf \
    "%s\t%s\t%s\t%s\t%s\n" \
    "$acc" \
    "${stats[0]}" \
    "${stats[1]}" \
    "${stats[2]}" \
    "$sha"

done


echo
echo "============================================================"
echo "STEP 03 PASS"
echo "NusG2020 trimming completed for all three formal profiles."
echo "End time: $(date)"
echo "============================================================"
