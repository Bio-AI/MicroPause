#!/usr/bin/env bash
#SBATCH --job-name=ecoli_align_reads
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=workflow/01_ecoli/00_logs/06_align_reads_%j.log
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/01_ecoli/00_scripts/06_align_reads.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

ROOT="$MICROPAUSE_ROOT/workflow/01_ecoli"

INDEX="$ROOT/00_reference/bowtie1_index/Ecoli_MG1655_NC_000913.3"

BAO_DIR="$ROOT/03_trimmed_fastq/bao2024"
LARSON_DIR="$ROOT/03_trimmed_fastq/larson2014"

OUT="$ROOT/05_alignment"

FASTQC_STATS="$ROOT/04_trimmed_fastq_qc/basic_statistics.tsv"

ENV="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin"
BOWTIE="$ENV/bowtie"
SAMTOOLS="$ENV/samtools"
PIGZ="$ENV/pigz"

THREADS="${SLURM_CPUS_PER_TASK:-8}"

BAO_SAMPLES=(
    SRR24324338
    SRR24324339
    SRR24324340
)

LARSON_SAMPLE="SRR1232430"

mkdir -p "$OUT"

echo "============================================================"
echo "05_zanting - E. coli"
echo "Step 06: read alignment"
echo "Reference: NC_000913.3"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "Threads: $THREADS"
echo "============================================================"
echo


# ============================================================
# 1. Software
# ============================================================

echo "===== Software versions ====="

"$BOWTIE" --version | head -n 3
"$SAMTOOLS" --version | head -n 2
"$PIGZ" --version

echo


# ============================================================
# 2. Validate reference index
# ============================================================

echo "===== Reference index validation ====="

INDEX_FILES=(
    "${INDEX}.1.ebwt"
    "${INDEX}.2.ebwt"
    "${INDEX}.3.ebwt"
    "${INDEX}.4.ebwt"
    "${INDEX}.rev.1.ebwt"
    "${INDEX}.rev.2.ebwt"
)

for f in "${INDEX_FILES[@]}"; do
    if [[ ! -s "$f" ]]; then
        echo "ERROR: missing Bowtie1 index file:"
        echo "$f"
        exit 1
    fi
done

echo "Reference index: PASS"
echo


# ============================================================
# 3. Validate all four input FASTQs before modifying outputs
# ============================================================

echo "===== Input FASTQ validation ====="

for acc in "${BAO_SAMPLES[@]}"; do

    fq="$BAO_DIR/${acc}.trimmed.fastq.gz"

    if [[ ! -s "$fq" ]]; then
        echo "ERROR: missing FASTQ:"
        echo "$fq"
        exit 1
    fi

    "$PIGZ" -t "$fq"
    echo "OK: $acc"

done

LARSON_FQ="$LARSON_DIR/${LARSON_SAMPLE}.trimmed.fastq.gz"

if [[ ! -s "$LARSON_FQ" ]]; then
    echo "ERROR: missing FASTQ:"
    echo "$LARSON_FQ"
    exit 1
fi

"$PIGZ" -t "$LARSON_FQ"
echo "OK: $LARSON_SAMPLE"

if [[ ! -s "$FASTQC_STATS" ]]; then
    echo "ERROR: Step 04 basic statistics missing:"
    echo "$FASTQC_STATS"
    exit 1
fi

echo "Input set: PASS"
echo


# ============================================================
# 4. Clear canonical Step 06 outputs
# ============================================================

rm -f \
    "$OUT"/*.sorted.bam \
    "$OUT"/*.sorted.bam.bai \
    "$OUT"/*.bowtie.log \
    "$OUT"/*.flagstat.txt \
    "$OUT/alignment_design.tsv" \
    "$OUT/alignment_summary.tsv"


# ============================================================
# 5. Bao et al. 2024
#
# Original author workflow:
#   bowtie default alignment
#   samtools view -q 20
#
# This is reproduced here.
# ============================================================

for acc in "${BAO_SAMPLES[@]}"; do

    FQ="$BAO_DIR/${acc}.trimmed.fastq.gz"

    BAM="$OUT/${acc}.sorted.bam"
    BOWTIE_LOG="$OUT/${acc}.bowtie.log"
    FLAGSTAT="$OUT/${acc}.flagstat.txt"

    echo
    echo "============================================================"
    echo "Bao2024 profile: $acc"
    echo "Bowtie1 default + MAPQ >=20"
    echo "============================================================"

    "$BOWTIE" \
        -q \
        -p "$THREADS" \
        -S \
        "$INDEX" \
        "$FQ" \
        2> "$BOWTIE_LOG" \
    | "$SAMTOOLS" view \
        -@ "$THREADS" \
        -b \
        -q 20 \
        - \
    | "$SAMTOOLS" sort \
        -@ "$THREADS" \
        -o "$BAM" \
        -

    "$SAMTOOLS" index "$BAM"

    "$SAMTOOLS" quickcheck -v "$BAM"

    "$SAMTOOLS" flagstat \
        -@ "$THREADS" \
        "$BAM" \
        > "$FLAGSTAT"

    if [[ ! -s "$BAM" || ! -s "$BAM.bai" ]]; then
        echo "ERROR: BAM or BAI missing: $acc"
        exit 1
    fi

    echo "Final BAM:"
    ls -lh "$BAM" "$BAM.bai"

done


# ============================================================
# 6. Larson et al. 2014
#
# Published Bowtie strategy:
#   -a -v 3 -m 1
#
# -m 1 suppresses reads with >1 reportable alignment.
# ============================================================

acc="$LARSON_SAMPLE"

FQ="$LARSON_FQ"

BAM="$OUT/${acc}.sorted.bam"
BOWTIE_LOG="$OUT/${acc}.bowtie.log"
FLAGSTAT="$OUT/${acc}.flagstat.txt"

echo
echo "============================================================"
echo "Larson2014 profile: $acc"
echo "Bowtie1 -a -v 3 -m 1"
echo "============================================================"

"$BOWTIE" \
    -q \
    -p "$THREADS" \
    -S \
    -a \
    -v 3 \
    -m 1 \
    "$INDEX" \
    "$FQ" \
    2> "$BOWTIE_LOG" \
| "$SAMTOOLS" view \
    -@ "$THREADS" \
    -b \
    -F 4 \
    - \
| "$SAMTOOLS" sort \
    -@ "$THREADS" \
    -o "$BAM" \
    -

"$SAMTOOLS" index "$BAM"

"$SAMTOOLS" quickcheck -v "$BAM"

"$SAMTOOLS" flagstat \
    -@ "$THREADS" \
    "$BAM" \
    > "$FLAGSTAT"

if [[ ! -s "$BAM" || ! -s "$BAM.bai" ]]; then
    echo "ERROR: BAM or BAI missing: $acc"
    exit 1
fi

echo "Final BAM:"
ls -lh "$BAM" "$BAM.bai"


# ============================================================
# 7. Frozen alignment design
# ============================================================

printf \
"study\tsample\trole\treference\taligner\talignment_rule\tpost_alignment_filter\n" \
> "$OUT/alignment_design.tsv"

printf \
"Bao2024\tSRR24324338\tprofile\tNC_000913.3\tBowtie1\tauthor_default\tMAPQ>=20\n" \
>> "$OUT/alignment_design.tsv"

printf \
"Bao2024\tSRR24324339\tprofile\tNC_000913.3\tBowtie1\tauthor_default\tMAPQ>=20\n" \
>> "$OUT/alignment_design.tsv"

printf \
"Bao2024\tSRR24324340\tprofile\tNC_000913.3\tBowtie1\tauthor_default\tMAPQ>=20\n" \
>> "$OUT/alignment_design.tsv"

printf \
"Larson2014\tSRR1232430\tprofile\tNC_000913.3\tBowtie1\t-a_-v3_-m1\tunique_mapping_by_-m1\n" \
>> "$OUT/alignment_design.tsv"


# ============================================================
# 8. Build compact alignment summary
# ============================================================

python - "$FASTQC_STATS" "$OUT" <<'PY'
import csv
import os
import re
import subprocess
import sys

stats_file = sys.argv[1]
out_dir = sys.argv[2]

samples = [
    ("SRR24324338", "Bao2024", "author_default;MAPQ>=20"),
    ("SRR24324339", "Bao2024", "author_default;MAPQ>=20"),
    ("SRR24324340", "Bao2024", "author_default;MAPQ>=20"),
    ("SRR1232430", "Larson2014", "-a;-v3;-m1"),
]

trimmed = {}

with open(stats_file) as handle:
    reader = csv.DictReader(handle, delimiter="\t")
    for row in reader:
        trimmed[row["sample"]] = int(row["total_sequences"])

rows = []

for sample, study, rule in samples:

    bam = os.path.join(
        out_dir,
        f"{sample}.sorted.bam"
    )

    log = os.path.join(
        out_dir,
        f"{sample}.bowtie.log"
    )

    final_reads = int(
        subprocess.check_output(
            ["samtools", "view", "-c", "-F", "4", bam],
            text=True,
        ).strip()
    )

    if sample not in trimmed:
        raise RuntimeError(
            f"Missing trimmed read count: {sample}"
        )

    trimmed_reads = trimmed[sample]

    retained_pct = (
        100.0 * final_reads / trimmed_reads
        if trimmed_reads
        else 0.0
    )

    log_text = open(
        log,
        encoding="utf-8",
        errors="replace"
    ).read()

    suppressed = 0

    m = re.search(
        r"reads with alignments suppressed due to -m:\s*"
        r"([\d,]+)",
        log_text,
        flags=re.IGNORECASE,
    )

    if m:
        suppressed = int(
            m.group(1).replace(",", "")
        )

    rows.append([
        sample,
        study,
        trimmed_reads,
        final_reads,
        f"{retained_pct:.2f}",
        suppressed,
        rule,
    ])

summary = os.path.join(
    out_dir,
    "alignment_summary.tsv"
)

with open(summary, "w", newline="") as handle:

    writer = csv.writer(
        handle,
        delimiter="\t"
    )

    writer.writerow([
        "sample",
        "study",
        "trimmed_reads",
        "final_bam_reads",
        "final_retained_percent",
        "multimappers_suppressed_by_m",
        "alignment_rule",
    ])

    writer.writerows(rows)

print(summary)
PY


# ============================================================
# 9. Final audit
# ============================================================

echo
echo "===== Alignment design ====="
column -t -s $'\t' \
    "$OUT/alignment_design.tsv" \
    || cat "$OUT/alignment_design.tsv"

echo
echo "===== Alignment summary ====="
column -t -s $'\t' \
    "$OUT/alignment_summary.tsv" \
    || cat "$OUT/alignment_summary.tsv"

echo
echo "===== Final BAM files ====="

for acc in \
    SRR24324338 \
    SRR24324339 \
    SRR24324340 \
    SRR1232430
do
    "$SAMTOOLS" quickcheck -v \
        "$OUT/${acc}.sorted.bam"

    ls -lh \
        "$OUT/${acc}.sorted.bam" \
        "$OUT/${acc}.sorted.bam.bai"
done

echo
echo "============================================================"
echo "STEP 06 PASS"
echo "Alignment completed for all four E. coli profiles."
echo "End time: $(date)"
echo "============================================================"
