#!/usr/bin/env bash
#SBATCH --job-name=ecoli_prepare_pause_masks
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=workflow/01_ecoli/00_logs/08_prepare_pause_masks_%j.log
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/01_ecoli/00_scripts/08_prepare_pause_masks.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

export LC_ALL=C

ROOT="$MICROPAUSE_ROOT/workflow/01_ecoli"

REF="$ROOT/00_reference"
ANN="$REF/annotation"

GFF="$REF/Ecoli_MG1655_NC_000913.3.gff.gz"
XLSX="$REF/gkae209_supplemental_file.xlsx"

HARD_MASK="$ANN/rRNA_tRNA_exclusion.bed"
RNA3_MASK="$ANN/small_stable_RNA_3prime_exclusion.tsv"

ENV="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin"

BEDTOOLS="$ENV/bedtools"
PYTHON="$ENV/python"

CHROM="NC_000913.3"
GENOME_LENGTH=4641652

mkdir -p "$ANN"


echo "============================================================"
echo "05_zanting - E. coli"
echo "Step 08: prepare pause-calling exclusion masks"
echo "Reference: NC_000913.3"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "============================================================"
echo


# ============================================================
# 1. Validate input sources
# ============================================================

echo "===== Input source validation ====="

if [[ ! -s "$GFF" ]]; then
    echo "ERROR: GFF missing:"
    echo "$GFF"
    exit 1
fi

if [[ ! -s "$XLSX" ]]; then
    echo "ERROR: Bao supplementary Excel missing:"
    echo "$XLSX"
    exit 1
fi

gzip -t "$GFF"

if ! zgrep -q \
    '^##sequence-region NC_000913\.3 1 4641652$' \
    "$GFF"
then
    echo "ERROR: GFF does not match NC_000913.3 / 4641652 bp"
    exit 1
fi

echo "GFF reference: PASS"

"$PYTHON" - "$XLSX" <<'PY'
import sys
import openpyxl

xlsx = sys.argv[1]

wb = openpyxl.load_workbook(
    xlsx,
    read_only=True,
    data_only=True,
)

sheet = "S3 tRNA_sRNA_filter"

if sheet not in wb.sheetnames:
    raise RuntimeError(
        f"Missing sheet: {sheet}"
    )

ws = wb[sheet]

rows = [
    row
    for row in ws.iter_rows(
        min_row=3,
        values_only=True,
    )
    if row[1] is not None
]

if len(rows) != 115:
    raise RuntimeError(
        f"Expected 115 S3 regions, found {len(rows)}"
    )

print("Bao S3 regions:", len(rows))
print("Bao S3 validation: PASS")
PY

echo


# ============================================================
# 2. Build rRNA/tRNA whole-region hard mask
#
# GFF:
#   1-based inclusive
#
# BED:
#   0-based half-open
#
# Conversion:
#   GFF start,end -> BED start-1,end
# ============================================================

echo "===== Build rRNA/tRNA hard mask ====="

TMP_FEATURES="$ANN/.rRNA_tRNA_features.tmp.bed"
TMP_MASK="$ANN/.rRNA_tRNA_exclusion.tmp.bed"

rm -f \
    "$TMP_FEATURES" \
    "$TMP_MASK" \
    "$HARD_MASK"


gzip -cd "$GFF" \
| awk -F '\t' '
    BEGIN {
        OFS="\t"
    }

    $0 !~ /^#/ &&
    ($3=="rRNA" || $3=="tRNA") {
        print $1, $4-1, $5, $3
    }
' \
| "$BEDTOOLS" sort -i - \
> "$TMP_FEATURES"


cut -f1-3 "$TMP_FEATURES" \
| "$BEDTOOLS" merge -i - \
> "$TMP_MASK"


mv -f "$TMP_MASK" "$HARD_MASK"


HARD_INTERVALS="$(
    wc -l < "$HARD_MASK"
)"

HARD_BP="$(
    awk '
    {
        bp += $3-$2
    }
    END {
        print bp+0
    }
    ' "$HARD_MASK"
)"


echo "Merged intervals: $HARD_INTERVALS"
echo "Masked genomic bp: $HARD_BP"


# Frozen expected values from validated old workflow

if [[ "$HARD_INTERVALS" -ne 108 ]]; then
    echo "ERROR: expected 108 merged rRNA/tRNA intervals."
    exit 1
fi

if [[ "$HARD_BP" -ne 38830 ]]; then
    echo "ERROR: expected 38830 masked genomic bp."
    exit 1
fi


rm -f "$TMP_FEATURES"

echo "rRNA/tRNA hard mask: PASS"
echo


# ============================================================
# 3. Build strand-specific exact 3' ends for
#    Bao S3 small/stable RNAs
#
# tRNAs are excluded here because they are already covered
# by the whole-region hard mask above.
# ============================================================

echo "===== Build small/stable RNA exact 3-prime mask ====="

rm -f "$RNA3_MASK"


"$PYTHON" - "$XLSX" "$RNA3_MASK" <<'PY'
import csv
import sys
import openpyxl

xlsx = sys.argv[1]
out = sys.argv[2]

CHROM = "NC_000913.3"
GENOME_LENGTH = 4_641_652


wb = openpyxl.load_workbook(
    xlsx,
    read_only=True,
    data_only=True,
)

ws = wb["S3 tRNA_sRNA_filter"]

records = []

for row in ws.iter_rows(
    min_row=3,
    values_only=True,
):

    strand = row[0]
    left = row[1]
    right = row[2]
    annotation = row[3]
    rna_type = row[4]

    if left is None:
        continue

    strand = str(strand).strip()
    annotation = str(annotation).strip()
    rna_type = str(rna_type).strip()

    left = int(left)
    right = int(right)

    # tRNAs are already removed by the whole-region hard mask.
    if rna_type == "tRNA":
        continue

    if strand == "+":
        three_prime = right

    elif strand == "-":
        three_prime = left

    else:
        raise RuntimeError(
            f"Unexpected strand: {strand}"
        )

    if not (
        1 <= three_prime <= GENOME_LENGTH
    ):
        raise RuntimeError(
            f"Invalid coordinate: {three_prime}"
        )

    records.append(
        (
            CHROM,
            three_prime,
            strand,
            annotation,
            rna_type,
        )
    )


if len(records) != 29:
    raise RuntimeError(
        f"Expected 29 non-tRNA records, "
        f"found {len(records)}"
    )


keys = {
    (r[1], r[2])
    for r in records
}

if len(keys) != len(records):
    raise RuntimeError(
        "Duplicate strand-specific "
        "small/stable RNA 3-prime coordinates"
    )


records.sort(
    key=lambda x: (
        x[0],
        x[1],
        x[2],
        x[3],
    )
)


with open(
    out,
    "w",
    newline="",
) as handle:

    writer = csv.writer(
        handle,
        delimiter="\t",
        lineterminator="\n",
    )

    writer.writerow([
        "chrom",
        "position_1based",
        "strand",
        "gene",
        "type",
    ])

    writer.writerows(records)


print(
    "Small/stable RNA exact 3-prime ends:",
    len(records),
)
PY


RNA3_COUNT="$(
    awk '
        NR>1 {n++}
        END {print n+0}
    ' "$RNA3_MASK"
)"

if [[ "$RNA3_COUNT" -ne 29 ]]; then
    echo "ERROR: expected 29 small/stable RNA 3-prime ends."
    exit 1
fi

echo "small/stable RNA exact 3-prime mask: PASS"
echo


# ============================================================
# 4. Final QC
# ============================================================

echo "===== Final mask summary ====="

echo "rRNA/tRNA merged intervals: $HARD_INTERVALS"
echo "rRNA/tRNA masked bp:        $HARD_BP"
echo "small/stable RNA 3' ends:   $RNA3_COUNT"

echo
echo "===== Output files ====="

ls -lh \
    "$HARD_MASK" \
    "$RNA3_MASK"

echo
echo "===== First hard-mask intervals ====="

head "$HARD_MASK"

echo
echo "===== Small/stable RNA 3-prime mask ====="

column -t -s $'\t' "$RNA3_MASK" \
|| cat "$RNA3_MASK"


echo
echo "============================================================"
echo "STEP 08 PASS"
echo "Pause-calling exclusion masks prepared."
echo "End time: $(date)"
echo "============================================================"
