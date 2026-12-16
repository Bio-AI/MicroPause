#!/usr/bin/env bash
#SBATCH --job-name=ecoli_raw_fastq_qc
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=workflow/01_ecoli/00_logs/02_raw_fastq_qc_%j.log
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/01_ecoli/00_scripts/02_raw_fastq_qc.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}


# ============================================================
# 05_zanting - E. coli
# Step 02: raw FASTQ quality control
#
# Samples:
#   SRR24324338
#   SRR24324339
#   SRR24324340
#   SRR1232430
# ============================================================


ROOT="$MICROPAUSE_ROOT/workflow/01_ecoli"

FASTQ_DIR="$ROOT/01_raw_data/fastq"
QC_ROOT="$ROOT/02_raw_fastq_qc"
FASTQC_OUT="$QC_ROOT/fastqc"

THREADS="${SLURM_CPUS_PER_TASK:-4}"

ENV="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin"
FASTQC="$ENV/fastqc"
PIGZ="$ENV/pigz"


ACCESSIONS=(
    SRR24324338
    SRR24324339
    SRR24324340
    SRR1232430
)


# ============================================================
# Clean previous Step 02 results and recreate output directory
# ============================================================

rm -rf "$FASTQC_OUT"

rm -f \
    "$QC_ROOT/fastqc_module_summary.tsv" \
    "$QC_ROOT/basic_statistics.tsv"

mkdir -p "$FASTQC_OUT"


echo "============================================================"
echo "05_zanting - E. coli"
echo "Step 02: raw FASTQ QC"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "Threads: $THREADS"
echo "============================================================"
echo


# ============================================================
# 1. Software checks
# ============================================================

if [[ ! -x "$FASTQC" ]]; then
    echo "ERROR: FastQC not found:"
    echo "$FASTQC"
    exit 1
fi

if [[ ! -x "$PIGZ" ]]; then
    echo "ERROR: pigz not found:"
    echo "$PIGZ"
    exit 1
fi


echo "===== Software versions ====="

"$FASTQC" --version
"$PIGZ" --version

echo


# ============================================================
# 2. Validate exact input set
# ============================================================

echo "===== Input FASTQ validation ====="


FASTQ_FILES=()

for acc in "${ACCESSIONS[@]}"; do

    fq="$FASTQ_DIR/${acc}.fastq.gz"

    if [[ ! -s "$fq" ]]; then
        echo "ERROR: missing or empty FASTQ:"
        echo "$fq"
        exit 1
    fi

    "$PIGZ" -t "$fq"

    FASTQ_FILES+=("$fq")

    echo "OK: $acc"
    ls -lh "$fq"

done


# Make sure no unexpected FASTQ.gz is present
mapfile -t ALL_FASTQ < <(
    find "$FASTQ_DIR" \
        -maxdepth 1 \
        -type f \
        -name '*.fastq.gz' \
        | sort
)

if [[ ${#ALL_FASTQ[@]} -ne 4 ]]; then
    echo
    echo "ERROR: expected exactly 4 raw FASTQ.gz files,"
    echo "but found ${#ALL_FASTQ[@]}:"
    printf '%s\n' "${ALL_FASTQ[@]}"
    exit 1
fi


echo
echo "Input set: PASS"


# ============================================================
# 3. Run FastQC
# ============================================================

echo
echo "===== Running FastQC ====="

"$FASTQC" \
    --threads "$THREADS" \
    --extract \
    --outdir "$FASTQC_OUT" \
    "${FASTQ_FILES[@]}"


echo
echo "FastQC run completed."


# ============================================================
# 4. Verify FastQC outputs
# ============================================================

echo
echo "===== Verify FastQC outputs ====="

for acc in "${ACCESSIONS[@]}"; do

    d="$FASTQC_OUT/${acc}_fastqc"
    html="$FASTQC_OUT/${acc}_fastqc.html"
    zip="$FASTQC_OUT/${acc}_fastqc.zip"

    if [[ ! -s "$d/fastqc_data.txt" ]]; then
        echo "ERROR: missing FastQC data for $acc"
        exit 1
    fi

    if [[ ! -s "$html" ]]; then
        echo "ERROR: missing FastQC HTML for $acc"
        exit 1
    fi

    if [[ ! -s "$zip" ]]; then
        echo "ERROR: missing FastQC ZIP for $acc"
        exit 1
    fi

    echo "OK: $acc"

done


# ============================================================
# 5. Module-status summary
# ============================================================

SUMMARY="$QC_ROOT/fastqc_module_summary.tsv"

printf "sample\tmodule\tstatus\n" > "$SUMMARY"


for acc in "${ACCESSIONS[@]}"; do

    data="$FASTQC_OUT/${acc}_fastqc/fastqc_data.txt"

    awk -v sample="$acc" '
        /^>>[^END]/ {
            line=$0
            sub(/^>>/, "", line)

            n=split(line, a, "\t")

            if (n >= 2) {
                print sample "\t" a[1] "\t" a[2]
            }
        }
    ' "$data" >> "$SUMMARY"

done


# ============================================================
# 6. Basic statistics
# ============================================================

BASIC="$QC_ROOT/basic_statistics.tsv"

printf \
"sample\ttotal_sequences\tsequence_length\tgc_percent\n" \
> "$BASIC"


for acc in "${ACCESSIONS[@]}"; do

    data="$FASTQC_OUT/${acc}_fastqc/fastqc_data.txt"

    total=$(
        awk -F'\t' \
        '$1=="Total Sequences"{print $2}' \
        "$data"
    )

    length=$(
        awk -F'\t' \
        '$1=="Sequence length"{print $2}' \
        "$data"
    )

    gc=$(
        awk -F'\t' \
        '$1=="%GC"{print $2}' \
        "$data"
    )


    if [[ -z "$total" || -z "$length" || -z "$gc" ]]; then
        echo "ERROR: incomplete FastQC basic statistics for $acc"
        exit 1
    fi


    printf \
        "%s\t%s\t%s\t%s\n" \
        "$acc" \
        "$total" \
        "$length" \
        "$gc" \
        >> "$BASIC"

done


# ============================================================
# 7. Final report
# ============================================================

echo
echo "===== Basic statistics ====="
column -t -s $'\t' "$BASIC" || cat "$BASIC"


echo
echo "===== FastQC module status counts ====="

awk -F'\t' '
NR > 1 {
    key=$3
    count[key]++
}
END {
    for (k in count) {
        print k "\t" count[k]
    }
}
' "$SUMMARY" \
| sort


echo
echo "============================================================"
echo "STEP 02 PASS"
echo "Raw FASTQ QC completed for all four E. coli samples."
echo "End time: $(date)"
echo "============================================================"
