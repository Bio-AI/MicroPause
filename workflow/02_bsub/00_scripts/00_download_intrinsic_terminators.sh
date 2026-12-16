#!/usr/bin/env bash
#SBATCH --job-name=bsub_terminator_source
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=workflow/02_bsub/00_logs/00_download_intrinsic_terminators_%j.log
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/02_bsub/00_scripts/00_download_intrinsic_terminators.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

ROOT="$MICROPAUSE_ROOT/workflow/02_bsub"
ANN="$ROOT/00_reference/annotation"

URL="https://cdn.elifesciences.org/articles/61880/elife-61880-supp2-v2.xlsx"
OUT="$ANN/elife-61880-supp2-v2.xlsx"
MANIFEST="$ANN/intrinsic_terminator_source.tsv"

PYTHON="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin/python"

TMP="${OUT%.xlsx}.tmp.xlsx"

mkdir -p "$ANN"
rm -f "$TMP"

echo "============================================================"
echo "05_zanting - B. subtilis"
echo "Intrinsic terminator source acquisition"
echo "Article: eLife 61880"
echo "DOI: 10.7554/eLife.61880"
echo "Start time: $(date)"
echo "============================================================"

echo
echo "===== Download Supplementary file 2 ====="

curl \
    -fL \
    --retry 3 \
    --retry-delay 3 \
    -o "$TMP" \
    "$URL"

if [[ ! -s "$TMP" ]]; then
    echo "ERROR: downloaded file is missing or empty"
    exit 1
fi

echo
echo "===== XLSX validation ====="

"$PYTHON" - "$TMP" <<'PY'
import sys
import openpyxl

path = sys.argv[1]

wb = openpyxl.load_workbook(
    path,
    read_only=True,
    data_only=True,
)

print("Workbook sheets:")

for ws in wb.worksheets:
    print(
        ws.title,
        "rows=",
        ws.max_row,
        "columns=",
        ws.max_column,
    )

print("XLSX readable: PASS")
PY

mv -f "$TMP" "$OUT"

SHA256="$(
    sha256sum "$OUT" |
    awk '{print $1}'
)"

printf "%s\t%s\n" \
    "field" "value" \
    "article" "NusG is an intrinsic transcription termination factor that stimulates motility and coordinates gene expression with NusA" \
    "doi" "10.7554/eLife.61880" \
    "source_url" "$URL" \
    "file" "elife-61880-supp2-v2.xlsx" \
    "description" "All intrinsic terminators identified by Term-seq in the WT strain" \
    "sha256" "$SHA256" \
    > "$MANIFEST"

echo
echo "===== Source manifest ====="

cat "$MANIFEST"

echo
echo "===== Downloaded file ====="

ls -lh "$OUT"

echo
echo "============================================================"
echo "INTRINSIC TERMINATOR SOURCE ACQUISITION PASS"
echo "============================================================"
