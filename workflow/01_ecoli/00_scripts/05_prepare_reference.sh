#!/usr/bin/env bash
#SBATCH --job-name=ecoli_prepare_reference
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=workflow/01_ecoli/00_logs/05_prepare_reference_%j.log
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/01_ecoli/00_scripts/05_prepare_reference.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}


# ============================================================
# 05_zanting - E. coli
# Step 05: prepare NC_000913.3 reference and Bowtie1 index
# ============================================================

ROOT="$MICROPAUSE_ROOT/workflow/01_ecoli"
REF_DIR="$ROOT/00_reference"
INDEX_DIR="$REF_DIR/bowtie1_index"

FA="$REF_DIR/Ecoli_MG1655_NC_000913.3.fa"
CHECKSUM="$REF_DIR/Ecoli_MG1655_NC_000913.3.fa.sha256"
INDEX_PREFIX="$INDEX_DIR/Ecoli_MG1655_NC_000913.3"

EXPECTED_CONTIG="NC_000913.3"
EXPECTED_LENGTH="4641652"
EXPECTED_SHA256="6b195feda4c66140f6762742eb8b30c2652f02b45878b174f5b00ef85ecc95d7"

ENV="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin"

SAMTOOLS="$ENV/samtools"
BOWTIE_BUILD="$ENV/bowtie-build"

CURL="$(command -v curl || true)"

mkdir -p "$REF_DIR" "$INDEX_DIR"


echo "============================================================"
echo "05_zanting - E. coli"
echo "Step 05: prepare reference"
echo "Reference: MG1655 NC_000913.3"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "============================================================"
echo


# ------------------------------------------------------------
# 1. Software checks
# ------------------------------------------------------------

if [[ -z "$CURL" || ! -x "$CURL" ]]; then
    echo "ERROR: curl not found."
    exit 1
fi

for exe in "$SAMTOOLS" "$BOWTIE_BUILD"; do
    if [[ ! -x "$exe" ]]; then
        echo "ERROR: executable not found:"
        echo "$exe"
        exit 1
    fi
done


echo "===== Software ====="
"$CURL" --version | head -n 1
"$SAMTOOLS" --version | head -n 2
"$BOWTIE_BUILD" --version | head -n 3
echo


# ------------------------------------------------------------
# 2. Download exact reference if absent
# ------------------------------------------------------------

if [[ ! -s "$FA" ]]; then

    echo "===== Downloading NC_000913.3 ====="

    TMP_FA="${FA}.tmp"

    rm -f "$TMP_FA"

    "$CURL" \
        -L \
        --fail \
        --retry 3 \
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_000913.3&rettype=fasta&retmode=text" \
        -o "$TMP_FA"

    if [[ ! -s "$TMP_FA" ]]; then
        echo "ERROR: reference download failed."
        exit 1
    fi

    mv "$TMP_FA" "$FA"

else

    echo "===== Reference FASTA already exists ====="
    ls -lh "$FA"

fi


# ------------------------------------------------------------
# 3. Verify exact FASTA checksum
# ------------------------------------------------------------

echo
echo "===== FASTA SHA256 verification ====="

OBSERVED_SHA256="$(
    sha256sum "$FA" | awk '{print $1}'
)"

echo "Observed: $OBSERVED_SHA256"
echo "Expected: $EXPECTED_SHA256"

if [[ "$OBSERVED_SHA256" != "$EXPECTED_SHA256" ]]; then
    echo "ERROR: FASTA SHA256 does not match frozen reference."
    exit 1
fi

printf "%s  %s\n" \
    "$OBSERVED_SHA256" \
    "$FA" \
    > "$CHECKSUM"


# ------------------------------------------------------------
# 4. Validate contig and length
# ------------------------------------------------------------

echo
echo "===== FASTA validation ====="

HEADER_CONTIG="$(
    head -n 1 "$FA" \
    | sed 's/^>//' \
    | awk '{print $1}'
)"

echo "Observed contig: $HEADER_CONTIG"
echo "Expected contig: $EXPECTED_CONTIG"

if [[ "$HEADER_CONTIG" != "$EXPECTED_CONTIG" ]]; then
    echo "ERROR: unexpected FASTA contig."
    exit 1
fi


"$SAMTOOLS" faidx "$FA"

OBSERVED_LENGTH="$(
    awk -v c="$EXPECTED_CONTIG" \
        '$1 == c {print $2}' \
        "$FA.fai"
)"

echo "Observed length: $OBSERVED_LENGTH"
echo "Expected length: $EXPECTED_LENGTH"

if [[ "$OBSERVED_LENGTH" != "$EXPECTED_LENGTH" ]]; then
    echo "ERROR: reference length mismatch."
    exit 1
fi


# Require exactly one FASTA sequence
N_CONTIGS="$(
    grep -c '^>' "$FA"
)"

if [[ "$N_CONTIGS" -ne 1 ]]; then
    echo "ERROR: expected exactly one FASTA sequence."
    echo "Observed: $N_CONTIGS"
    exit 1
fi


# ------------------------------------------------------------
# 5. Rebuild Bowtie1 index
# ------------------------------------------------------------

echo
echo "===== Building Bowtie1 index ====="

rm -f \
    "${INDEX_PREFIX}.1.ebwt" \
    "${INDEX_PREFIX}.2.ebwt" \
    "${INDEX_PREFIX}.3.ebwt" \
    "${INDEX_PREFIX}.4.ebwt" \
    "${INDEX_PREFIX}.rev.1.ebwt" \
    "${INDEX_PREFIX}.rev.2.ebwt"

"$BOWTIE_BUILD" \
    "$FA" \
    "$INDEX_PREFIX"


# ------------------------------------------------------------
# 6. Verify expected index files
# ------------------------------------------------------------

echo
echo "===== Verify Bowtie1 index ====="

INDEX_FILES=(
    "${INDEX_PREFIX}.1.ebwt"
    "${INDEX_PREFIX}.2.ebwt"
    "${INDEX_PREFIX}.3.ebwt"
    "${INDEX_PREFIX}.4.ebwt"
    "${INDEX_PREFIX}.rev.1.ebwt"
    "${INDEX_PREFIX}.rev.2.ebwt"
)

for f in "${INDEX_FILES[@]}"; do

    if [[ ! -s "$f" ]]; then
        echo "ERROR: missing Bowtie1 index file:"
        echo "$f"
        exit 1
    fi

    ls -lh "$f"

done


echo
echo "===== Final FASTA ====="
head -n 1 "$FA"
cat "$FA.fai"

echo
echo "===== SHA256 ====="
cat "$CHECKSUM"


echo
echo "============================================================"
echo "STEP 05 PASS"
echo "NC_000913.3 reference and Bowtie1 index prepared."
echo "End time: $(date)"
echo "============================================================"
