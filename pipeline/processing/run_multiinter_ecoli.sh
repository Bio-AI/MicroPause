#!/bin/bash
#SBATCH --job-name=multiinter_ecoli
#SBATCH --output=logs/multiinter_ecoli_%j.log
#SBATCH --time=01:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1

set -euo pipefail

cd /data/szhao_data/03_Bacterial

command -v bedtools >/dev/null 2>&1 || { echo "ERROR: bedtools not found"; exit 1; }

mkdir -p results/consensus/per_sample_bed

SAMPLES=(
SRR1232430
SRR1603659
SRR24324338
SRR24324339
SRR24324340
)

PLUS_BEDS=()
MINUS_BEDS=()

for S in "${SAMPLES[@]}"; do
    IN="${S}/${S}.trimmed.RNAstrand.3end.paraclu.cut.tsv"

    PLUS="results/consensus/per_sample_bed/${S}.paraclu.cut.plus.bed"
    MINUS="results/consensus/per_sample_bed/${S}.paraclu.cut.minus.bed"

    echo "===== ${S} ====="

    if [ ! -s "$IN" ]; then
        echo "ERROR: missing input $IN"
        exit 1
    fi

    awk -v S="$S" 'BEGIN{OFS="\t"} $1 !~ /^#/ && $2=="+" {
        start0=$3-1
        if (start0 < 0) start0=0
        print $1, start0, $4, S"_cluster_"NR, $6, "+"
    }' "$IN" | sort -k1,1 -k2,2n -k3,3n > "$PLUS"

    awk -v S="$S" 'BEGIN{OFS="\t"} $1 !~ /^#/ && $2=="-" {
        start0=$3-1
        if (start0 < 0) start0=0
        print $1, start0, $4, S"_cluster_"NR, $6, "-"
    }' "$IN" | sort -k1,1 -k2,2n -k3,3n > "$MINUS"

    echo -n "plus BED intervals: "
    wc -l < "$PLUS"

    echo -n "minus BED intervals: "
    wc -l < "$MINUS"

    PLUS_BEDS+=("$PLUS")
    MINUS_BEDS+=("$MINUS")
done

bedtools multiinter \
    -header \
    -names "${SAMPLES[@]}" \
    -i "${PLUS_BEDS[@]}" \
    > results/consensus/ecoli_plus.multiinter.tsv

bedtools multiinter \
    -header \
    -names "${SAMPLES[@]}" \
    -i "${MINUS_BEDS[@]}" \
    > results/consensus/ecoli_minus.multiinter.tsv

TMP_SUMMARY="results/consensus/ecoli_multiinter_support_summary.tmp.tsv"
SUMMARY="results/consensus/ecoli_multiinter_support_summary.tsv"

rm -f "$TMP_SUMMARY" "$SUMMARY"

awk -v strand="+" 'NR>1 {count[$4]++} END {for (k in count) print strand "\t" k "\t" count[k]}' \
    results/consensus/ecoli_plus.multiinter.tsv >> "$TMP_SUMMARY"

awk -v strand="-" 'NR>1 {count[$4]++} END {for (k in count) print strand "\t" k "\t" count[k]}' \
    results/consensus/ecoli_minus.multiinter.tsv >> "$TMP_SUMMARY"

{
    echo -e "strand\tsupport_count\tn_intervals"
    sort -k1,1 -k2,2n "$TMP_SUMMARY"
} > "$SUMMARY"

rm -f "$TMP_SUMMARY"

echo "===== support summary ====="
cat "$SUMMARY"

echo "All done."
