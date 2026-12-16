#!/usr/bin/env bash
#SBATCH --job-name=ecoli_ref_source_audit
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=workflow/01_ecoli/00_logs/00_audit_reference_sources_%j.log
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/01_ecoli/00_scripts/00_audit_reference_sources.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

ROOT="$MICROPAUSE_ROOT/workflow/01_ecoli"
REF="$ROOT/00_reference"

GFF="$REF/Ecoli_MG1655_NC_000913.3.gff.gz"
XLSX="$REF/gkae209_supplemental_file.xlsx"

EXPECTED_GFF_SHA="afdf03dc1d06e423d874ee29d9e0df14f5d32baf893f4da9f93aa721eb5f495e"
EXPECTED_XLSX_SHA="5e1a2b70caa6e152c327898b5fc07273afa453990d5bbb37d92e10f989172f96"

NCBI_GFF_URL="https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/005/845/GCF_000005845.2_ASM584v2/GCF_000005845.2_ASM584v2_genomic.gff.gz"

BAO_DOI="10.1093/nar/gkae209"
BAO_ARTICLE_URL="https://academic.oup.com/nar/article/52/8/4556/7637899"
BAO_FILENAME="gkae209_supplemental_file.xlsx"

echo "============================================================"
echo "05_zanting - E. coli"
echo "Reference-source audit"
echo "IMPORTANT: this script does NOT overwrite analysis inputs."
echo "============================================================"

for f in "$GFF" "$XLSX"; do
    if [[ ! -s "$f" ]]; then
        echo "ERROR: missing file: $f"
        exit 1
    fi
done

echo
echo "===== Existing file SHA256 ====="

GFF_SHA=$(sha256sum "$GFF" | awk '{print $1}')
XLSX_SHA=$(sha256sum "$XLSX" | awk '{print $1}')

echo "GFF:        $GFF_SHA"
echo "Bao Excel:  $XLSX_SHA"

[[ "$GFF_SHA" == "$EXPECTED_GFF_SHA" ]] || {
    echo "ERROR: GFF SHA256 changed"
    exit 1
}

[[ "$XLSX_SHA" == "$EXPECTED_XLSX_SHA" ]] || {
    echo "ERROR: Bao Excel SHA256 changed"
    exit 1
}

echo "Existing input fingerprints: PASS"

echo
echo "===== GFF reference validation ====="

gzip -t "$GFF"

zgrep -q \
    '^##sequence-region NC_000913\.3 1 4641652$' \
    "$GFF" || {
        echo "ERROR: unexpected GFF reference"
        exit 1
    }

echo "NC_000913.3 / 4641652 bp: PASS"

echo
echo "===== Bao supplementary validation ====="

python - "$XLSX" <<'PY'
import sys
import openpyxl

path = sys.argv[1]

wb = openpyxl.load_workbook(
    path,
    read_only=True,
    data_only=True,
)

sheet = "S3 tRNA_sRNA_filter"

if sheet not in wb.sheetnames:
    raise RuntimeError(f"Missing sheet: {sheet}")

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
        f"Expected 115 S3 records, found {len(rows)}"
    )

print("Sheet:", sheet)
print("Records:", len(rows))
print("Bao supplementary validation: PASS")
PY

echo
echo "===== Provenance ====="
echo "NCBI GFF source:"
echo "$NCBI_GFF_URL"
echo
echo "Bao DOI:"
echo "$BAO_DOI"
echo "Bao article:"
echo "$BAO_ARTICLE_URL"
echo "Expected supplementary filename:"
echo "$BAO_FILENAME"

printf "%s\t%s\n" \
    "field" "value" \
    "reference_sequence" "NC_000913.3" \
    "genome_length" "4641652" \
    "gff_file" "Ecoli_MG1655_NC_000913.3.gff.gz" \
    "gff_source_url" "$NCBI_GFF_URL" \
    "gff_sha256" "$EXPECTED_GFF_SHA" \
    "bao_doi" "$BAO_DOI" \
    "bao_article_url" "$BAO_ARTICLE_URL" \
    "bao_supplementary_file" "$BAO_FILENAME" \
    "bao_supplementary_sha256" "$EXPECTED_XLSX_SHA" \
    > "$REF/reference_source_manifest.tsv"

echo
echo "===== Manifest ====="
cat "$REF/reference_source_manifest.tsv"

echo
echo "============================================================"
echo "REFERENCE SOURCE AUDIT PASS"
echo "No existing analysis input or result was modified."
echo "============================================================"
