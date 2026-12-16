#!/usr/bin/env bash
#SBATCH --job-name=bsub_bowtie1_index
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=workflow/02_bsub/00_logs/05_build_bowtie1_index_%j.log
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/02_bsub/00_scripts/05_build_bowtie1_index.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

ROOT="$MICROPAUSE_ROOT/workflow/02_bsub"

REF="$ROOT/00_reference/Bsubtilis_168_NC_000964.3.fa"
INDEX_DIR="$ROOT/00_reference/bowtie1_index"
PREFIX="$INDEX_DIR/Bsubtilis_168_NC_000964.3"

BOWTIE_BUILD="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin/bowtie-build"

EXPECTED_SHA256="a334e891ffc0e307f23f48842775d3383177a9d9cb5d5075b552a2cccddfe139"
EXPECTED_LENGTH="4215606"
EXPECTED_HEADER=">NC_000964.3 Bacillus subtilis subsp. subtilis str. 168 complete genome"

echo "============================================================"
echo "05_zanting - B. subtilis"
echo "Step 05: reference validation + Bowtie1 index"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "============================================================"

if [[ ! -s "$REF" ]]; then
    echo "ERROR: Reference FASTA not found:"
    echo "$REF"
    exit 1
fi

if [[ ! -x "$BOWTIE_BUILD" ]]; then
    echo "ERROR: bowtie-build not found:"
    echo "$BOWTIE_BUILD"
    exit 1
fi

echo
echo "===== Reference ====="
echo "$REF"

header=$(head -1 "$REF")
echo "Header:"
echo "$header"

if [[ "$header" != "$EXPECTED_HEADER" ]]; then
    echo "ERROR: Unexpected FASTA header"
    exit 1
fi

length=$(awk '
BEGIN {n=0}
/^>/ {next}
{n += length($0)}
END {print n}
' "$REF")

echo
echo "Genome length:"
echo "$length"

if [[ "$length" != "$EXPECTED_LENGTH" ]]; then
    echo "ERROR: Unexpected genome length"
    exit 1
fi

sha=$(sha256sum "$REF" | awk '{print $1}')

echo
echo "SHA256:"
echo "$sha"

if [[ "$sha" != "$EXPECTED_SHA256" ]]; then
    echo "ERROR: Reference SHA256 mismatch"
    exit 1
fi

echo
echo "===== Bowtie-build ====="
"$BOWTIE_BUILD" --version | head -1

mkdir -p "$INDEX_DIR"

echo
echo "Building Bowtie1 index..."

"$BOWTIE_BUILD" \
    "$REF" \
    "$PREFIX"

echo
echo "===== Index validation ====="

EXPECTED=(
    "$PREFIX.1.ebwt"
    "$PREFIX.2.ebwt"
    "$PREFIX.3.ebwt"
    "$PREFIX.4.ebwt"
    "$PREFIX.rev.1.ebwt"
    "$PREFIX.rev.2.ebwt"
)

for f in "${EXPECTED[@]}"; do
    if [[ ! -s "$f" ]]; then
        echo "ERROR: Missing or empty index file:"
        echo "$f"
        exit 1
    fi
done

ls -lh "$INDEX_DIR"

echo
echo "============================================================"
echo "STEP 05 REFERENCE PASS"
echo "End time: $(date)"
echo "============================================================"
