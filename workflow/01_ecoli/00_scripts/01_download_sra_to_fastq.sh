#!/usr/bin/env bash
#SBATCH --job-name=ecoli_download_sra_to_fastq
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=workflow/01_ecoli/00_logs/01_download_sra_to_fastq_%j.log
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/01_ecoli/00_scripts/01_download_sra_to_fastq.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}


# ============================================================
# 05_zanting - E. coli
# Step 01: download SRA -> validate -> FASTQ -> gzip -> QC
#
# Samples:
#   SRR24324338
#   SRR24324339
#   SRR24324340
#   SRR1232430
#
# This script is rerun-safe:
#   - existing valid SRA files are reused
#   - completed .fastq.gz files are reused
#   - incomplete uncompressed FASTQ files cause the script
#     to stop rather than silently overwrite them
# ============================================================


ROOT="$MICROPAUSE_ROOT/workflow/01_ecoli"
RAW="$ROOT/01_raw_data"

SRA_DIR="$RAW/sra"
FASTQ_DIR="$RAW/fastq"
TMP_ROOT="$RAW/fasterq_tmp"

THREADS="${SLURM_CPUS_PER_TASK:-8}"


# ------------------------------------------------------------
# Explicit software paths
# ------------------------------------------------------------

ENV="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin"

PREFETCH="$ENV/prefetch"
VDB_VALIDATE="$ENV/vdb-validate"
FASTERQ="$ENV/fasterq-dump"
PIGZ="$ENV/pigz"


ACCESSIONS=(
    SRR24324338
    SRR24324339
    SRR24324340
    SRR1232430
)


mkdir -p \
    "$SRA_DIR" \
    "$FASTQ_DIR" \
    "$TMP_ROOT"


echo "============================================================"
echo "05_zanting - E. coli"
echo "Step 01: download SRA -> FASTQ"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "Threads: $THREADS"
echo "============================================================"
echo


# ------------------------------------------------------------
# Software checks
# ------------------------------------------------------------

for exe in \
    "$PREFETCH" \
    "$VDB_VALIDATE" \
    "$FASTERQ" \
    "$PIGZ"
do
    if [[ ! -x "$exe" ]]; then
        echo "ERROR: executable not found:"
        echo "$exe"
        exit 1
    fi
done


echo "===== Software versions ====="

"$PREFETCH" --version
"$VDB_VALIDATE" --version
"$FASTERQ" --version
"$PIGZ" --version

echo


echo "===== Disk space before processing ====="
df -h "$RAW"
echo


# ============================================================
# Process samples
# ============================================================

for acc in "${ACCESSIONS[@]}"; do

    SRA="$SRA_DIR/$acc/$acc.sra"
    TMP="$TMP_ROOT/$acc"


    echo
    echo "============================================================"
    echo "Processing sample: $acc"
    echo "============================================================"


    # --------------------------------------------------------
    # 1. Download SRA if needed
    # --------------------------------------------------------

    if [[ -s "$SRA" ]]; then

        echo
        echo "===== SRA already exists: $acc ====="
        ls -lh "$SRA"

    else

        echo
        echo "===== Downloading SRA: $acc ====="

        rm -rf "$SRA_DIR/$acc"

        "$PREFETCH" \
            "$acc" \
            --output-directory "$SRA_DIR" \
            --max-size u

        if [[ ! -s "$SRA" ]]; then
            echo "ERROR: SRA download did not produce:"
            echo "$SRA"
            exit 1
        fi

        echo
        echo "Downloaded SRA:"
        ls -lh "$SRA"

    fi


    # --------------------------------------------------------
    # 2. Validate SRA
    # --------------------------------------------------------

    echo
    echo "===== Validating SRA: $acc ====="

    "$VDB_VALIDATE" "$SRA"


    # --------------------------------------------------------
    # 3. Detect already-completed FASTQ output
    # --------------------------------------------------------

    shopt -s nullglob
    EXISTING_GZ=("$FASTQ_DIR"/"${acc}"*.fastq.gz)
    EXISTING_FQ=("$FASTQ_DIR"/"${acc}"*.fastq)
    shopt -u nullglob


    if [[ ${#EXISTING_GZ[@]} -gt 0 ]]; then

        if [[ ${#EXISTING_FQ[@]} -gt 0 ]]; then
            echo "ERROR: Both compressed and uncompressed FASTQ files"
            echo "exist for $acc."
            echo "Manual inspection is required."
            exit 1
        fi

        echo
        echo "===== FASTQ.gz already exists: $acc ====="

        for gz in "${EXISTING_GZ[@]}"; do
            "$PIGZ" -t "$gz"
            echo "OK: $gz"
            ls -lh "$gz"
        done

        echo
        echo "Completed output already present; skipping conversion."
        continue

    fi


    if [[ ${#EXISTING_FQ[@]} -gt 0 ]]; then
        echo "ERROR: Uncompressed FASTQ already exists for $acc:"
        printf '%s\n' "${EXISTING_FQ[@]}"
        echo "This may indicate an interrupted previous run."
        echo "Inspect it before rerunning."
        exit 1
    fi


    # --------------------------------------------------------
    # 4. Convert SRA to FASTQ
    # --------------------------------------------------------

    echo
    echo "===== Converting SRA to FASTQ: $acc ====="

    rm -rf "$TMP"
    mkdir -p "$TMP"

    "$FASTERQ" \
        "$SRA" \
        --split-files \
        --threads "$THREADS" \
        --outdir "$FASTQ_DIR" \
        --temp "$TMP" \
        --progress


    # --------------------------------------------------------
    # 5. Verify FASTQ generation
    # --------------------------------------------------------

    shopt -s nullglob
    FASTQ_FILES=("$FASTQ_DIR"/"${acc}"*.fastq)
    shopt -u nullglob

    if [[ ${#FASTQ_FILES[@]} -eq 0 ]]; then
        echo "ERROR: No FASTQ generated for $acc"
        exit 1
    fi


    echo
    echo "Generated FASTQ file(s):"

    for fq in "${FASTQ_FILES[@]}"; do
        if [[ ! -s "$fq" ]]; then
            echo "ERROR: Empty FASTQ file:"
            echo "$fq"
            exit 1
        fi

        ls -lh "$fq"
    done


    # --------------------------------------------------------
    # 6. Compress FASTQ
    # --------------------------------------------------------

    echo
    echo "===== Compressing FASTQ: $acc ====="

    for fq in "${FASTQ_FILES[@]}"; do

        "$PIGZ" \
            -n \
            -p "$THREADS" \
            "$fq"

    done


    # --------------------------------------------------------
    # 7. Test compressed FASTQ integrity
    # --------------------------------------------------------

    echo
    echo "===== Testing FASTQ.gz integrity: $acc ====="

    shopt -s nullglob
    GZ_FILES=("$FASTQ_DIR"/"${acc}"*.fastq.gz)
    shopt -u nullglob

    if [[ ${#GZ_FILES[@]} -eq 0 ]]; then
        echo "ERROR: No compressed FASTQ generated for $acc"
        exit 1
    fi


    for gz in "${GZ_FILES[@]}"; do

        "$PIGZ" -t "$gz"

        echo "OK: $gz"
        ls -lh "$gz"

    done


    # --------------------------------------------------------
    # 8. Remove sample-specific temporary directory
    # --------------------------------------------------------

    rm -rf "$TMP"

    echo
    echo "Completed sample: $acc"

done


# ============================================================
# Final audit
# ============================================================

echo
echo "============================================================"
echo "Final audit"
echo "============================================================"


for acc in "${ACCESSIONS[@]}"; do

    SRA="$SRA_DIR/$acc/$acc.sra"

    if [[ ! -s "$SRA" ]]; then
        echo "ERROR: Missing final SRA:"
        echo "$SRA"
        exit 1
    fi


    shopt -s nullglob
    GZ_FILES=("$FASTQ_DIR"/"${acc}"*.fastq.gz)
    shopt -u nullglob

    if [[ ${#GZ_FILES[@]} -eq 0 ]]; then
        echo "ERROR: Missing final FASTQ.gz for $acc"
        exit 1
    fi


    for gz in "${GZ_FILES[@]}"; do
        "$PIGZ" -t "$gz"
    done

done


echo
echo "===== Generate FASTQ SHA256 checksums ====="

cd "$FASTQ_DIR"

sha256sum ./*.fastq.gz > SHA256SUMS.txt


echo
echo "===== Final SRA files ====="

for acc in "${ACCESSIONS[@]}"; do
    ls -lh "$SRA_DIR/$acc/$acc.sra"
done


echo
echo "===== Final FASTQ files ====="

ls -lh ./*.fastq.gz


echo
echo "===== SHA256 ====="

cat SHA256SUMS.txt


echo
echo "===== Disk space after processing ====="

df -h "$RAW"


echo
echo "============================================================"
echo "STEP 01 PASS"
echo "All four E. coli samples completed successfully."
echo "End time: $(date)"
echo "============================================================"


rmdir "$TMP_ROOT" 2>/dev/null || true
