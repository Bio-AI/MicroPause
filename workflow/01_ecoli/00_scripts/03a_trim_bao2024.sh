#!/usr/bin/env bash
#SBATCH --job-name=ecoli_trim_bao2024
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=workflow/01_ecoli/00_logs/03a_trim_bao2024_%j.log
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/01_ecoli/00_scripts/03a_trim_bao2024.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

ROOT="$MICROPAUSE_ROOT/workflow/01_ecoli"

IN_DIR="$ROOT/01_raw_data/fastq"
OUT_DIR="$ROOT/03_trimmed_fastq/bao2024"
TMP_ROOT="$OUT_DIR/.tmp"

ENV="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin"
CUTADAPT="$ENV/cutadapt"
PIGZ="$ENV/pigz"

THREADS="${SLURM_CPUS_PER_TASK:-8}"

SAMPLES=(
    SRR24324338
    SRR24324339
    SRR24324340
)

mkdir -p "$OUT_DIR" "$TMP_ROOT"

echo "============================================================"
echo "05_zanting - E. coli"
echo "Step 03a: Bao 2024 NET-seq trimming"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "Threads: $THREADS"
echo "============================================================"
echo

echo "===== Software versions ====="
"$CUTADAPT" --version
"$PIGZ" --version
echo

for acc in "${SAMPLES[@]}"; do

    INPUT="$IN_DIR/${acc}.fastq.gz"
    FINAL="$OUT_DIR/${acc}.trimmed.fastq.gz"
    TMP="$TMP_ROOT/$acc"

    echo
    echo "============================================================"
    echo "Processing sample: $acc"
    echo "============================================================"

    if [[ ! -s "$INPUT" ]]; then
        echo "ERROR: missing input FASTQ:"
        echo "$INPUT"
        exit 1
    fi

    "$PIGZ" -t "$INPUT"

    # Overwrite policy: remove previous result for this step.
    rm -f "$FINAL"
    rm -rf "$TMP"
    mkdir -p "$TMP"

    echo
    echo "===== Step 1/7: quality trimming (-q 20) ====="

    "$CUTADAPT" \
        -q 20 \
        --cores="$THREADS" \
        -o "$TMP/01_qualitytrim.fastq.gz" \
        "$INPUT"

    echo
    echo "===== Step 2/7: remove downstream adapter ====="

    "$CUTADAPT" \
        -a AGATCGGAAGAGCACACGTCTGAACTCCAGTCAC \
        --cores="$THREADS" \
        -o "$TMP/02_nodownstream.fastq.gz" \
        "$TMP/01_qualitytrim.fastq.gz"

    echo
    echo "===== Step 3/7: remove GAB technical sequence ====="

    "$CUTADAPT" \
        -a CACAGTCAGTGTACATCGCTAAGTGACT \
        --cores="$THREADS" \
        -o "$TMP/03_noGAB.fastq.gz" \
        "$TMP/02_nodownstream.fastq.gz"

    echo
    echo "===== Step 4/7: remove control technical sequence ====="

    "$CUTADAPT" \
        -a TCGCGTTGCGGGTCGACTCCGTGTACAT \
        --cores="$THREADS" \
        -o "$TMP/04_nocontrol.fastq.gz" \
        "$TMP/03_noGAB.fastq.gz"

    echo
    echo "===== Step 5/7: remove 5-prime adapter ====="

    "$CUTADAPT" \
        -g TCCGACGATCATTGATGGTGCCTACAG \
        --cores="$THREADS" \
        -o "$TMP/05_noadapter.fastq.gz" \
        "$TMP/04_nocontrol.fastq.gz"

    echo
    echo "===== Step 6/7: remove reads containing N ====="

    "$CUTADAPT" \
        --max-n 0 \
        --cores="$THREADS" \
        -o "$TMP/06_completetrim.fastq.gz" \
        "$TMP/05_noadapter.fastq.gz"

    echo
    echo "===== Step 7/7: minimum length 10 nt ====="

    "$CUTADAPT" \
        -m 10 \
        --cores="$THREADS" \
        -o "$TMP/07_finaltrim.fastq.gz" \
        "$TMP/06_completetrim.fastq.gz"

    if [[ ! -s "$TMP/07_finaltrim.fastq.gz" ]]; then
        echo "ERROR: final trimmed FASTQ missing or empty: $acc"
        exit 1
    fi

    "$PIGZ" -t "$TMP/07_finaltrim.fastq.gz"

    mv -f \
        "$TMP/07_finaltrim.fastq.gz" \
        "$FINAL"

    rm -rf "$TMP"

    echo
    echo "Final output:"
    ls -lh "$FINAL"

done

rmdir "$TMP_ROOT" 2>/dev/null || true

echo
echo "===== Final Bao trimmed FASTQ files ====="

for acc in "${SAMPLES[@]}"; do
    FINAL="$OUT_DIR/${acc}.trimmed.fastq.gz"

    if [[ ! -s "$FINAL" ]]; then
        echo "ERROR: missing final output: $FINAL"
        exit 1
    fi

    "$PIGZ" -t "$FINAL"
    ls -lh "$FINAL"
done

echo
echo "============================================================"
echo "STEP 03a PASS"
echo "Bao 2024 trimming completed for all three samples."
echo "End time: $(date)"
echo "============================================================"
