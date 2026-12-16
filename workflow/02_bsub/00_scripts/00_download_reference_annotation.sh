#!/usr/bin/env bash
#SBATCH --job-name=bsub_ref_annotation
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=workflow/02_bsub/00_logs/00_download_reference_annotation_%j.log
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/02_bsub/00_scripts/00_download_reference_annotation.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

ROOT="$MICROPAUSE_ROOT/workflow/02_bsub"
ANN="$ROOT/00_reference/annotation"

PREFIX="GCF_000009045.1_ASM904v1"
BASE="https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/009/045/${PREFIX}"

GFF="${PREFIX}_genomic.gff.gz"
REPORT="${PREFIX}_assembly_report.txt"
MD5FILE="md5checksums.txt"

CHROM="NC_000964.3"
GENOME_LENGTH=4215606

mkdir -p "$ANN"

TMP="$(mktemp -d "$ANN/.download_tmp.XXXXXX")"

cleanup() {
    rm -rf "$TMP"
}
trap cleanup EXIT

echo "============================================================"
echo "05_zanting - B. subtilis"
echo "Reference annotation acquisition"
echo "Assembly: GCF_000009045.1 / ASM904v1"
echo "Reference sequence: NC_000964.3"
echo "Source: $BASE"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "============================================================"

echo
echo "===== Download official NCBI files ====="

curl -fL --retry 3 --retry-delay 3 \
    -o "$TMP/$GFF" \
    "$BASE/$GFF"

curl -fL --retry 3 --retry-delay 3 \
    -o "$TMP/$REPORT" \
    "$BASE/$REPORT"

curl -fL --retry 3 --retry-delay 3 \
    -o "$TMP/$MD5FILE" \
    "$BASE/$MD5FILE"

echo
echo "===== NCBI MD5 validation ====="

cd "$TMP"

grep -E \
    "${PREFIX}_(genomic\.gff\.gz|assembly_report\.txt)$" \
    "$MD5FILE" \
    > selected_md5.txt

if [[ "$(wc -l < selected_md5.txt)" -ne 2 ]]; then
    echo "ERROR: expected 2 MD5 records"
    cat selected_md5.txt
    exit 1
fi

md5sum -c selected_md5.txt

echo
echo "===== Reference-version validation ====="

gzip -t "$GFF"

if ! zgrep -q \
    "^##sequence-region ${CHROM} 1 ${GENOME_LENGTH}$" \
    "$GFF"
then
    echo "ERROR: GFF does not match ${CHROM} / ${GENOME_LENGTH} bp"
    exit 1
fi

if ! grep -Fq \
    'GCF_000009045.1' \
    "$REPORT"
then
    echo "ERROR: assembly report does not contain GCF_000009045.1"
    exit 1
fi

if ! grep -q \
    'NC_000964\.3' \
    "$REPORT"
then
    echo "ERROR: assembly report does not contain NC_000964.3"
    exit 1
fi

echo "Assembly accession: PASS"
echo "Reference sequence: PASS"
echo "Genome length: PASS"

echo
echo "===== Install validated source files ====="

cp -f "$GFF" \
    "$ANN/$GFF"

cp -f "$REPORT" \
    "$ANN/$REPORT"

cp -f "$MD5FILE" \
    "$ANN/$MD5FILE"

cd "$ROOT"

GFF_SHA="$(
    sha256sum "$ANN/$GFF" |
    awk '{print $1}'
)"

printf "%s\t%s\n" \
    "field" "value" \
    "assembly_accession" "GCF_000009045.1" \
    "assembly_name" "ASM904v1" \
    "reference_sequence" "NC_000964.3" \
    "genome_length" "4215606" \
    "source_base_url" "$BASE" \
    "gff_file" "$GFF" \
    "assembly_report" "$REPORT" \
    "ncbi_md5_file" "$MD5FILE" \
    "gff_sha256" "$GFF_SHA" \
    > "$ANN/reference_annotation_source.tsv"

echo
echo "===== Installed files ====="

ls -lh \
    "$ANN/$GFF" \
    "$ANN/$REPORT" \
    "$ANN/$MD5FILE" \
    "$ANN/reference_annotation_source.tsv"

echo
echo "===== Source manifest ====="

cat "$ANN/reference_annotation_source.tsv"

echo
echo "============================================================"
echo "REFERENCE ANNOTATION PREPARATION PASS"
echo "End time: $(date)"
echo "============================================================"
