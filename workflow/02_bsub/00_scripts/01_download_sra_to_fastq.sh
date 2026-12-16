#!/usr/bin/env bash
#SBATCH --job-name=bsub_sra_fastq
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=workflow/02_bsub/00_logs/01_download_sra_to_fastq_%j.log
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/02_bsub/00_scripts/01_download_sra_to_fastq.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

ROOT="$MICROPAUSE_ROOT/workflow/02_bsub"

SRA_DIR="$ROOT/01_raw_data/sra"
FASTQ_DIR="$ROOT/01_raw_data/fastq"
TMP_DIR="$ROOT/01_raw_data/.fasterq_tmp"

TOOLROOT="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin"

PREFETCH="$TOOLROOT/prefetch"
VDB_VALIDATE="$TOOLROOT/vdb-validate"
FASTERQ="$TOOLROOT/fasterq-dump"
PIGZ="$TOOLROOT/pigz"

ACCESSIONS=(
    SRR10987372
    SRR10987373
    SRR10987374
)

mkdir -p \
    "$SRA_DIR" \
    "$FASTQ_DIR" \
    "$TMP_DIR"

cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT


echo "============================================================"
echo "05_zanting - B. subtilis"
echo "Step 01: download SRA -> FASTQ"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "Threads: ${SLURM_CPUS_PER_TASK}"
echo "============================================================"

echo
echo "===== Formal profiles ====="
printf '%s\n' "${ACCESSIONS[@]}"

echo
echo "===== Software versions ====="

for tool in \
    "$PREFETCH" \
    "$VDB_VALIDATE" \
    "$FASTERQ"
do
    if [[ ! -x "$tool" ]]; then
        echo "ERROR: missing executable: $tool"
        exit 1
    fi

    echo -n "$tool : "
    "$tool" --version | head -n 1
done

if [[ ! -x "$PIGZ" ]]; then
    echo "ERROR: pigz not found: $PIGZ"
    exit 1
fi

"$PIGZ" --version | head -n 1

echo
echo "===== Disk space before processing ====="
df -h "$ROOT"


for acc in "${ACCESSIONS[@]}"; do

    echo
    echo "============================================================"
    echo "Processing sample: $acc"
    echo "============================================================"

    SRA_FILE="$SRA_DIR/$acc/$acc.sra"
    FINAL_FASTQ_GZ="$FASTQ_DIR/$acc.fastq.gz"


    if [[ ! -s "$SRA_FILE" ]]; then

        echo
        echo "===== Downloading SRA: $acc ====="

        "$PREFETCH" \
            "$acc" \
            --output-directory "$SRA_DIR"

    else

        echo
        echo "===== Existing SRA found: $acc ====="
        ls -lh "$SRA_FILE"

    fi


    if [[ ! -s "$SRA_FILE" ]]; then
        echo "ERROR: SRA file missing after prefetch:"
        echo "$SRA_FILE"
        exit 1
    fi


    echo
    echo "===== Validating SRA: $acc ====="

    "$VDB_VALIDATE" \
        "$SRA_FILE"


    if [[ -s "$FINAL_FASTQ_GZ" ]]; then

        echo
        echo "===== Existing FASTQ.gz found: $acc ====="

        "$PIGZ" -t \
            "$FINAL_FASTQ_GZ"

        echo "FASTQ.gz integrity: PASS"

    else

        echo
        echo "===== Converting SRA to FASTQ: $acc ====="

        rm -rf "$TMP_DIR/$acc"
        mkdir -p "$TMP_DIR/$acc"

        "$FASTERQ" \
            --split-files \
            -e "$SLURM_CPUS_PER_TASK" \
            -t "$TMP_DIR/$acc" \
            -O "$FASTQ_DIR" \
            "$SRA_FILE"


        shopt -s nullglob
        produced_fastq=(
            "$FASTQ_DIR/${acc}"*.fastq
        )
        shopt -u nullglob


        if (( ${#produced_fastq[@]} != 1 )); then
            echo "ERROR: expected exactly one FASTQ for $acc"
            echo "Found: ${#produced_fastq[@]}"
            printf '%s\n' "${produced_fastq[@]}"
            exit 1
        fi


        produced="${produced_fastq[0]}"

        if [[ "$produced" != "$FASTQ_DIR/$acc.fastq" ]]; then
            mv \
                "$produced" \
                "$FASTQ_DIR/$acc.fastq"
        fi


        echo
        echo "Generated FASTQ:"
        ls -lh "$FASTQ_DIR/$acc.fastq"


        echo
        echo "===== Compressing FASTQ: $acc ====="

        "$PIGZ" \
            -p "$SLURM_CPUS_PER_TASK" \
            "$FASTQ_DIR/$acc.fastq"


        rm -rf "$TMP_DIR/$acc"

    fi


    if [[ ! -s "$FINAL_FASTQ_GZ" ]]; then
        echo "ERROR: final FASTQ.gz missing:"
        echo "$FINAL_FASTQ_GZ"
        exit 1
    fi


    echo
    echo "===== Testing FASTQ.gz integrity: $acc ====="

    "$PIGZ" -t \
        "$FINAL_FASTQ_GZ"

    echo "FASTQ.gz integrity: PASS"

    ls -lh \
        "$FINAL_FASTQ_GZ"

done


echo
echo "============================================================"
echo "Final audit"
echo "============================================================"


shopt -s nullglob
all_fastq=(
    "$FASTQ_DIR"/*.fastq.gz
)
shopt -u nullglob


if (( ${#all_fastq[@]} != 3 )); then
    echo "ERROR: expected exactly 3 formal FASTQ.gz files"
    printf '%s\n' "${all_fastq[@]}"
    exit 1
fi


for acc in "${ACCESSIONS[@]}"; do

    if [[ ! -s "$FASTQ_DIR/$acc.fastq.gz" ]]; then
        echo "ERROR: missing formal FASTQ: $acc"
        exit 1
    fi

done


if [[ -e "$FASTQ_DIR/SRR1232437.fastq.gz" ]]; then
    echo "ERROR: SRR1232437 must not enter the main B. subtilis dataset"
    exit 1
fi


MANIFEST="$ROOT/01_raw_data/raw_fastq_manifest.tsv"

printf \
"sample\treads\tcompressed_bytes\tsha256\n" \
> "$MANIFEST"


for acc in "${ACCESSIONS[@]}"; do

    fq="$FASTQ_DIR/$acc.fastq.gz"

    reads=$(
        gzip -dc "$fq" \
        | awk '
            END {
                if (NR % 4 != 0) {
                    exit 2
                }
                print NR / 4
            }
        '
    )

    bytes=$(
        stat -c '%s' "$fq"
    )

    sha=$(
        sha256sum "$fq" \
        | awk '{print $1}'
    )

    printf \
    "%s\t%s\t%s\t%s\n" \
    "$acc" \
    "$reads" \
    "$bytes" \
    "$sha" \
    >> "$MANIFEST"

done


echo
echo "===== Final FASTQ files ====="

for acc in "${ACCESSIONS[@]}"; do
    ls -lh \
        "$FASTQ_DIR/$acc.fastq.gz"
done


echo
echo "===== FASTQ manifest ====="

column -t -s $'\t' \
    "$MANIFEST"


echo
echo "============================================================"
echo "STEP 01 PASS"
echo "All three formal B. subtilis profiles completed successfully."
echo "End time: $(date)"
echo "============================================================"
