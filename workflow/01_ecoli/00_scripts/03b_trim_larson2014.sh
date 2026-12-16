#!/usr/bin/env bash
#SBATCH --job-name=ecoli_trim_larson2014
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=workflow/01_ecoli/00_logs/03b_trim_larson2014_%j.log
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/01_ecoli/00_scripts/03b_trim_larson2014.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

ROOT="$MICROPAUSE_ROOT/workflow/01_ecoli"

INPUT="$ROOT/01_raw_data/fastq/SRR1232430.fastq.gz"
OUT_DIR="$ROOT/03_trimmed_fastq/larson2014"
OUTPUT="$OUT_DIR/SRR1232430.trimmed.fastq.gz"

ENV="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin"
CUTADAPT="$ENV/cutadapt"
PIGZ="$ENV/pigz"

THREADS="${SLURM_CPUS_PER_TASK:-8}"

mkdir -p "$OUT_DIR"

echo "============================================================"
echo "05_zanting - E. coli"
echo "Step 03b: Larson 2014 NET-seq trimming"
echo "Sample: SRR1232430"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "Threads: $THREADS"
echo "============================================================"
echo

echo "===== Software versions ====="
"$CUTADAPT" --version
"$PIGZ" --version
echo

if [[ ! -s "$INPUT" ]]; then
    echo "ERROR: missing input FASTQ:"
    echo "$INPUT"
    exit 1
fi

"$PIGZ" -t "$INPUT"

# Overwrite policy.
rm -f "$OUTPUT"

echo "===== Input FASTQ ====="
ls -lh "$INPUT"

echo
echo "===== Removing Larson NET-seq 3-prime adapter ====="

"$CUTADAPT" \
    -a TCGTATGCCGTCTTCTGCTTG \
    -O 4 \
    -m 1 \
    --cores="$THREADS" \
    -o "$OUTPUT" \
    "$INPUT"

if [[ ! -s "$OUTPUT" ]]; then
    echo "ERROR: final trimmed FASTQ missing or empty."
    exit 1
fi

"$PIGZ" -t "$OUTPUT"

echo
echo "===== Final Larson trimmed FASTQ ====="
ls -lh "$OUTPUT"

echo
echo "============================================================"
echo "STEP 03b PASS"
echo "Larson 2014 trimming completed successfully."
echo "End time: $(date)"
echo "============================================================"
