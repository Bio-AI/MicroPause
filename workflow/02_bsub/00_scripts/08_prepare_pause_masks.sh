#!/usr/bin/env bash
#SBATCH --job-name=bsub_prepare_pause_masks
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=workflow/02_bsub/00_logs/08_prepare_pause_masks_%j.log
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/02_bsub/00_scripts/08_prepare_pause_masks.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

export LC_ALL=C

ROOT="$MICROPAUSE_ROOT/workflow/02_bsub"

ANN="$ROOT/00_reference/annotation"

GFF="$ANN/GCF_000009045.1_ASM904v1_genomic.gff.gz"

HARD_MASK="$ANN/rRNA_tRNA_exclusion.bed"
RNA3_MASK="$ANN/small_stable_RNA_3prime_exclusion.tsv"

BEDTOOLS="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin/bedtools"
PYTHON="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin/python"

CHROM="NC_000964.3"
GENOME_LENGTH=4215606

EXPECTED_HARD_INTERVALS=116
EXPECTED_HARD_BP=52640
EXPECTED_SMALL_RNA=29

EXPECTED_HARD_SHA256="65462bfd5fa90f163ec1ecd2e3debd4b306eaea1a99f7a3361dfb5056320e813"
EXPECTED_SMALL_SHA256="91a1cd984380720d0cd4544b09df975e9f58fd445b59fe923545fb1cd0101f12"

echo "============================================================"
echo "05_zanting - B. subtilis"
echo "Step 08: prepare pause-calling exclusion masks"
echo "Reference: NC_000964.3"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "============================================================"

echo
echo "===== Input source validation ====="

if [[ ! -s "$GFF" ]]; then
    echo "ERROR: GFF missing:"
    echo "$GFF"
    exit 1
fi

if [[ ! -x "$BEDTOOLS" ]]; then
    echo "ERROR: bedtools not found:"
    echo "$BEDTOOLS"
    exit 1
fi

if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: python not found:"
    echo "$PYTHON"
    exit 1
fi

gzip -t "$GFF"

if ! zgrep -q \
    '^##sequence-region NC_000964\.3 1 4215606$' \
    "$GFF"
then
    echo "ERROR: GFF does not match NC_000964.3 / 4215606 bp"
    exit 1
fi

echo "GFF reference: PASS"

echo
echo "===== Build rRNA/tRNA whole-region hard mask ====="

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

echo "Raw feature counts:"

awk '
{
    n[$4]++
}
END {
    for (x in n)
        print x, n[x]
}
' "$TMP_FEATURES" \
| sort

cut -f1-3 "$TMP_FEATURES" \
| "$BEDTOOLS" merge -i - \
> "$TMP_MASK"

mv -f \
    "$TMP_MASK" \
    "$HARD_MASK"

HARD_INTERVALS="$(
    wc -l < "$HARD_MASK"
)"

HARD_BP="$(
    awk '
    {
        total += $3-$2
    }
    END {
        print total+0
    }
    ' "$HARD_MASK"
)"

echo "Merged intervals: $HARD_INTERVALS"
echo "Masked genomic bp: $HARD_BP"

if [[ "$HARD_INTERVALS" -ne "$EXPECTED_HARD_INTERVALS" ]]; then
    echo "ERROR: expected $EXPECTED_HARD_INTERVALS merged intervals"
    exit 1
fi

if [[ "$HARD_BP" -ne "$EXPECTED_HARD_BP" ]]; then
    echo "ERROR: expected $EXPECTED_HARD_BP masked bp"
    exit 1
fi

rm -f "$TMP_FEATURES"

echo "rRNA/tRNA hard mask: PASS"

echo
echo "===== Build small/stable RNA exact 3-prime mask ====="

rm -f "$RNA3_MASK"

"$PYTHON" - "$GFF" "$RNA3_MASK" <<'PY'
import gzip
import sys
from urllib.parse import unquote

gff = sys.argv[1]
out = sys.argv[2]

CHROM = "NC_000964.3"
GENOME_LENGTH = 4_215_606

small_rna_genes = {
    "scr",
    "bsrC",
    "sncO",
    "sncZ",
    "roxS",
    "fsrA",
    "srrA",
    "csfG",
    "surG",
    "surX",
    "surA",
    "ncrF",
    "asrE",
    "bsrF",
    "ssrSA",
    "aimX",
    "apbT",
    "asrG",
    "rnpB",
    "surC",
    "sdaM",
    "ratA",
    "asrH",
    "surF",
    "ssrSB",
    "auzJ",
    "bsrI",
    "ssrA",
    "srlX",
}


def parse_attrs(text):
    result = {}

    for item in text.split(";"):
        if "=" in item:
            key, value = item.split("=", 1)
            result[key] = unquote(value)

    return result


rows = []

with gzip.open(gff, "rt") as handle:

    for line in handle:

        if line.startswith("#"):
            continue

        fields = line.rstrip("\n").split("\t")

        if len(fields) < 9:
            continue

        chrom = fields[0]
        feature = fields[2]
        start = int(fields[3])
        end = int(fields[4])
        strand = fields[6]

        attrs = parse_attrs(fields[8])
        gene = attrs.get("gene")

        if gene not in small_rna_genes:
            continue

        if feature not in {
            "transcript",
            "scRNA",
            "antisense_RNA",
        }:
            continue

        if chrom != CHROM:
            raise RuntimeError(
                f"Unexpected chromosome for {gene}: {chrom}"
            )

        if strand == "+":
            three_prime = end

        elif strand == "-":
            three_prime = start

        else:
            raise RuntimeError(
                f"Unexpected strand for {gene}: {strand}"
            )

        if not 1 <= three_prime <= GENOME_LENGTH:
            raise RuntimeError(
                f"Invalid 3prime coordinate for {gene}: {three_prime}"
            )

        product = attrs.get(
            "product",
            "NA",
        )

        rows.append(
            (
                chrom,
                three_prime,
                strand,
                gene,
                feature,
                product,
            )
        )


found = {
    row[3]
    for row in rows
}

missing = (
    small_rna_genes
    - found
)

if missing:
    raise RuntimeError(
        "Missing reviewed genes from GFF: "
        + ", ".join(sorted(missing))
    )

if len(rows) != len(small_rna_genes):
    raise RuntimeError(
        f"Expected {len(small_rna_genes)} RNA records, "
        f"found {len(rows)}"
    )

keys = {
    (
        row[1],
        row[2],
    )
    for row in rows
}

if len(keys) != len(rows):
    raise RuntimeError(
        "Duplicate strand-specific small/stable RNA "
        "3prime coordinates"
    )

rows.sort(
    key=lambda x: (
        x[0],
        x[1],
        x[2],
        x[3],
    )
)

with open(out, "w") as handle:

    handle.write(
        "chrom\t"
        "position_1based\t"
        "strand\t"
        "gene\t"
        "feature\t"
        "product\n"
    )

    for row in rows:
        handle.write(
            "\t".join(map(str, row))
            + "\n"
        )

print(
    "Small/stable RNA 3prime ends:",
    len(rows),
)
PY

RNA3_COUNT="$(
    awk '
        NR>1 {
            n++
        }
        END {
            print n+0
        }
    ' "$RNA3_MASK"
)"

if [[ "$RNA3_COUNT" -ne "$EXPECTED_SMALL_RNA" ]]; then
    echo "ERROR: expected $EXPECTED_SMALL_RNA small/stable RNA 3prime ends"
    exit 1
fi

echo "small/stable RNA exact 3-prime mask: PASS"

echo
echo "===== Deterministic validation ====="

HARD_SHA="$(
    sha256sum "$HARD_MASK" \
    | awk '{print $1}'
)"

SMALL_SHA="$(
    sha256sum "$RNA3_MASK" \
    | awk '{print $1}'
)"

echo "rRNA/tRNA SHA256: $HARD_SHA"
echo "small RNA SHA256: $SMALL_SHA"

if [[ "$HARD_SHA" != "$EXPECTED_HARD_SHA256" ]]; then
    echo "ERROR: rebuilt rRNA/tRNA mask SHA256 mismatch"
    exit 1
fi

if [[ "$SMALL_SHA" != "$EXPECTED_SMALL_SHA256" ]]; then
    echo "ERROR: rebuilt small-RNA mask SHA256 mismatch"
    exit 1
fi

echo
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
echo "============================================================"
echo "STEP 08 PASS"
echo "Pause-calling exclusion masks prepared."
echo "End time: $(date)"
echo "============================================================"
