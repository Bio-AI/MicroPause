#!/usr/bin/env bash
#SBATCH --job-name=bsub_raw_fastqc
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=workflow/02_bsub/00_logs/02_raw_fastq_qc_%j.log
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/02_bsub/00_scripts/02_raw_fastq_qc.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

ROOT="$MICROPAUSE_ROOT/workflow/02_bsub"

IN="$ROOT/01_raw_data/fastq"
MANIFEST="$ROOT/01_raw_data/raw_fastq_manifest.tsv"
OUT="$ROOT/02_raw_fastq_qc"

FASTQC="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin/fastqc"
PIGZ="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin/pigz"
UNZIP="$(command -v unzip)"

SAMPLES=(
    SRR10987372
    SRR10987373
    SRR10987374
)

SOURCE="NusG2020"

mkdir -p "$OUT"


echo "============================================================"
echo "05_zanting - B. subtilis"
echo "Step 02: raw FASTQ QC"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "Threads: ${SLURM_CPUS_PER_TASK}"
echo "============================================================"

echo
echo "===== Software versions ====="

if [[ ! -x "$FASTQC" ]]; then
    echo "ERROR: FastQC not found: $FASTQC"
    exit 1
fi

if [[ ! -x "$PIGZ" ]]; then
    echo "ERROR: pigz not found: $PIGZ"
    exit 1
fi

if [[ -z "$UNZIP" || ! -x "$UNZIP" ]]; then
    echo "ERROR: unzip not found"
    exit 1
fi

"$FASTQC" --version
"$PIGZ" --version | head -n 1
echo "unzip: $UNZIP"


# ============================================================
# Input validation
# ============================================================

echo
echo "===== Input validation ====="

if [[ ! -s "$MANIFEST" ]]; then
    echo "ERROR: Step 01 manifest missing:"
    echo "$MANIFEST"
    exit 1
fi

FASTQ_FILES=()

for sample in "${SAMPLES[@]}"; do

    fq="$IN/${sample}.fastq.gz"

    if [[ ! -s "$fq" ]]; then
        echo "ERROR: missing FASTQ:"
        echo "$fq"
        exit 1
    fi

    "$PIGZ" -t "$fq"

    FASTQ_FILES+=("$fq")

    echo "OK:"
    ls -lh "$fq"

done


shopt -s nullglob
all_fastq=( "$IN"/*.fastq.gz )
shopt -u nullglob

if (( ${#all_fastq[@]} != 3 )); then
    echo "ERROR: expected exactly 3 raw FASTQ.gz files"
    printf '%s\n' "${all_fastq[@]}"
    exit 1
fi


# ============================================================
# Reuse complete FastQC outputs when possible
# ============================================================

all_fastqc_present=1

for sample in "${SAMPLES[@]}"; do

    zip="$OUT/${sample}_fastqc.zip"
    html="$OUT/${sample}_fastqc.html"

    if [[ ! -s "$zip" || ! -s "$html" ]]; then
        all_fastqc_present=0
        break
    fi

    if ! "$UNZIP" -t "$zip" >/dev/null; then
        all_fastqc_present=0
        break
    fi

done


if (( all_fastqc_present == 1 )); then

    echo
    echo "===== Existing FastQC outputs complete ====="
    echo "Reusing existing ZIP/HTML files."
    echo "FastQC will not be rerun."

else

    echo
    echo "===== Running FastQC ====="

    "$FASTQC" \
        -t "$SLURM_CPUS_PER_TASK" \
        -o "$OUT" \
        "${FASTQ_FILES[@]}"

fi


# ============================================================
# Validate FastQC outputs
# ============================================================

echo
echo "===== FastQC output validation ====="

for sample in "${SAMPLES[@]}"; do

    zip="$OUT/${sample}_fastqc.zip"
    html="$OUT/${sample}_fastqc.html"

    if [[ ! -s "$zip" ]]; then
        echo "ERROR: missing FastQC ZIP:"
        echo "$zip"
        exit 1
    fi

    if [[ ! -s "$html" ]]; then
        echo "ERROR: missing FastQC HTML:"
        echo "$html"
        exit 1
    fi

    "$UNZIP" -t "$zip" >/dev/null

    echo "OK: $sample"

done


# ============================================================
# Basic Statistics
#
# Important:
# Do not use early "exit" inside awk pipelines under pipefail.
# ============================================================

BASIC="$OUT/basic_statistics.tsv"

printf \
"sample\tsource\ttotal_sequences\tsequence_length\tgc_percent\n" \
> "$BASIC"


for sample in "${SAMPLES[@]}"; do

    zip="$OUT/${sample}_fastqc.zip"

    total=$(
        "$UNZIP" -p "$zip" '*/fastqc_data.txt' \
        | awk -F'\t' '
            $1=="Total Sequences" {
                value=$2
            }
            END {
                print value
            }
        '
    )

    length=$(
        "$UNZIP" -p "$zip" '*/fastqc_data.txt' \
        | awk -F'\t' '
            $1=="Sequence length" {
                value=$2
            }
            END {
                print value
            }
        '
    )

    gc=$(
        "$UNZIP" -p "$zip" '*/fastqc_data.txt' \
        | awk -F'\t' '
            $1=="%GC" {
                value=$2
            }
            END {
                print value
            }
        '
    )


    if [[ -z "$total" || -z "$length" || -z "$gc" ]]; then
        echo "ERROR: failed to parse FastQC Basic Statistics:"
        echo "$sample"
        exit 1
    fi


    printf \
    "%s\t%s\t%s\t%s\t%s\n" \
    "$sample" \
    "$SOURCE" \
    "$total" \
    "$length" \
    "$gc" \
    >> "$BASIC"

done


# ============================================================
# FastQC module status
# ============================================================

MODULES="$OUT/fastqc_module_summary.tsv"

printf \
"sample\tsource\tmodule\tstatus\n" \
> "$MODULES"


for sample in "${SAMPLES[@]}"; do

    zip="$OUT/${sample}_fastqc.zip"

    "$UNZIP" -p \
        "$zip" \
        '*/summary.txt' \
    | awk \
        -F'\t' \
        -v OFS='\t' \
        -v sample="$sample" \
        -v source="$SOURCE" '
        {
            print sample, source, $2, tolower($1)
        }
    ' >> "$MODULES"

done


# ============================================================
# Cross-check against Step 01 manifest
# ============================================================

echo
echo "===== Cross-check against Step 01 manifest ====="

for sample in "${SAMPLES[@]}"; do

    manifest_reads=$(
        awk \
        -F'\t' \
        -v sample="$sample" '
            NR>1 && $1==sample {
                value=$2
            }
            END {
                print value
            }
        ' "$MANIFEST"
    )

    fastqc_reads=$(
        awk \
        -F'\t' \
        -v sample="$sample" '
            NR>1 && $1==sample {
                value=$3
            }
            END {
                print value
            }
        ' "$BASIC"
    )


    if [[ -z "$manifest_reads" || -z "$fastqc_reads" ]]; then
        echo "ERROR: read-count lookup failed:"
        echo "$sample"
        exit 1
    fi


    if [[ "$manifest_reads" != "$fastqc_reads" ]]; then
        echo "ERROR: read-count mismatch for $sample"
        echo "Step 01 manifest: $manifest_reads"
        echo "FastQC:           $fastqc_reads"
        exit 1
    fi

    echo "$sample : $fastqc_reads reads : MATCH"

done


# ============================================================
# Structural checks
# ============================================================

basic_rows=$(
    awk 'END{print NR-1}' "$BASIC"
)

module_samples=$(
    awk -F'\t' '
        NR>1 {
            seen[$1]=1
        }
        END {
            print length(seen)
        }
    ' "$MODULES"
)

if (( basic_rows != 3 )); then
    echo "ERROR: expected 3 Basic Statistics rows"
    echo "Observed: $basic_rows"
    exit 1
fi

if (( module_samples != 3 )); then
    echo "ERROR: module table does not contain exactly 3 samples"
    echo "Observed: $module_samples"
    exit 1
fi


# ============================================================
# Final report
# ============================================================

echo
echo "===== Basic statistics ====="

column -t -s $'\t' \
    "$BASIC"


echo
echo "===== Non-PASS FastQC modules ====="

awk -F'\t' '
NR==1 || $4!="pass"
' "$MODULES" \
| column -t -s $'\t'


echo
echo "===== Output files ====="

find "$OUT" \
    -maxdepth 1 \
    -type f \
    -printf '%f\t%k KB\n' \
| sort


echo
echo "============================================================"
echo "STEP 02 PASS"
echo "Raw FASTQ QC completed for all three formal B. subtilis profiles."
echo "End time: $(date)"
echo "============================================================"
