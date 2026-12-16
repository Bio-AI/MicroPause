#!/usr/bin/env bash
#SBATCH --job-name=bsub_trim_qc
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=12G
#SBATCH --output=workflow/02_bsub/00_logs/04_trimmed_fastq_qc_%j.log

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/02_bsub/00_scripts/04_trimmed_fastq_qc.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

ROOT="$MICROPAUSE_ROOT/workflow/02_bsub"
IN="$ROOT/03_trimmed_fastq"
OUT="$ROOT/04_trimmed_fastq_qc"

mkdir -p "$OUT"

echo "============================================================"
echo "05_zanting - B. subtilis"
echo "Step 04: trimmed FASTQ QC"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "============================================================"

echo
echo "===== Software ====="
fastqc --version

echo
echo "===== Input FASTQ ====="
ls -lh "$IN"/*.trimmed.fastq.gz

echo
echo "===== FastQC ====="

fastqc \
    --threads 6 \
    --outdir "$OUT" \
    "$IN"/SRR10987372.trimmed.fastq.gz \
    "$IN"/SRR10987373.trimmed.fastq.gz \
    "$IN"/SRR10987374.trimmed.fastq.gz

echo
echo "===== Output ====="
find "$OUT" -maxdepth 1 -type f -printf '%f\t%s bytes\n' | sort

echo
echo "============================================================"
echo "STEP 04 FASTQC COMPLETED"
echo "End time: $(date)"
echo "============================================================"
