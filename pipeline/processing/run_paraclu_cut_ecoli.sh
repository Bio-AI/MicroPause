#!/bin/bash
#SBATCH --job-name=paraclu_cut
#SBATCH --output=logs/paraclu_cut_%j.log
#SBATCH --time=12:00:00
#SBATCH --mem=20G
#SBATCH --cpus-per-task=1

set -euo pipefail

cd /data/szhao_data/03_Bacterial
mkdir -p logs

MIN_VALUE=30
MAX_LEN=200
MIN_DENSITY=2

SAMPLES=(
SRR1232430
SRR1603659
SRR24324338
SRR24324339
SRR24324340
)

for S in "${SAMPLES[@]}"; do
    IN="${S}/${S}.trimmed.RNAstrand.3end.paraclu_input.tsv"
    RAW="${S}/${S}.trimmed.RNAstrand.3end.paraclu.raw.tmp.tsv"
    CUT_TMP="${S}/${S}.trimmed.RNAstrand.3end.paraclu.cut.tmp.tsv"
    CUT="${S}/${S}.trimmed.RNAstrand.3end.paraclu.cut.tsv"

    echo "===== ${S} ====="
    echo "Input: ${IN}"
    echo "Output: ${CUT}"

    if [ ! -s "$IN" ]; then
        echo "ERROR: input file missing or empty: $IN"
        exit 1
    fi

    rm -f "$RAW" "$CUT_TMP" "$CUT"

    paraclu "${MIN_VALUE}" "$IN" > "$RAW"

    python scripts/paraclu_cut_manual.py \
        -l "${MAX_LEN}" \
        -d "${MIN_DENSITY}" \
        "$RAW" > "$CUT_TMP"

    mv "$CUT_TMP" "$CUT"
    rm -f "$RAW"

    echo -n "Cut clusters: "
    wc -l < "$CUT"
done

echo "All samples finished."
