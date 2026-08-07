#!/bin/bash
#SBATCH --job-name=summit10_l200
#SBATCH --output=logs/summit10_l200_%j.log
#SBATCH --time=02:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1

set -euo pipefail

cd /data/szhao_data/03_Bacterial

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan

command -v bedtools >/dev/null 2>&1 || { echo "ERROR: bedtools not found"; exit 1; }

mkdir -p logs
mkdir -p results/consensus_summit10_l200/per_sample_bed
mkdir -p results/consensus_summit10_l200/summary

SAMPLES=(
SRR1232430
SRR1603659
SRR24324338
SRR24324339
SRR24324340
)

echo "===== make summit ±10 bp BED files from original l200.d2 cut clusters ====="
python scripts/make_summit10_l200_beds_ecoli.py

echo
echo "===== per-sample summit BED summary ====="
cat results/consensus_summit10_l200/summary/summit10_l200_per_sample_summary.tsv

PLUS_BEDS=()
MINUS_BEDS=()

for S in "${SAMPLES[@]}"; do
    PLUS="results/consensus_summit10_l200/per_sample_bed/${S}.summit10.l200.d2.plus.bed"
    MINUS="results/consensus_summit10_l200/per_sample_bed/${S}.summit10.l200.d2.minus.bed"

    if [ ! -s "$PLUS" ]; then
        echo "ERROR: missing plus BED $PLUS"
        exit 1
    fi

    if [ ! -s "$MINUS" ]; then
        echo "ERROR: missing minus BED $MINUS"
        exit 1
    fi

    echo
    echo "===== ${S} ====="
    echo -n "plus summit10 intervals: "
    wc -l < "$PLUS"
    echo -n "minus summit10 intervals: "
    wc -l < "$MINUS"

    PLUS_BEDS+=("$PLUS")
    MINUS_BEDS+=("$MINUS")
done

echo
echo "===== bedtools multiinter on summit ±10 bp intervals ====="

bedtools multiinter \
    -header \
    -names "${SAMPLES[@]}" \
    -i "${PLUS_BEDS[@]}" \
    > results/consensus_summit10_l200/ecoli_plus.summit10.l200.d2.multiinter.tsv

bedtools multiinter \
    -header \
    -names "${SAMPLES[@]}" \
    -i "${MINUS_BEDS[@]}" \
    > results/consensus_summit10_l200/ecoli_minus.summit10.l200.d2.multiinter.tsv

echo
echo "===== support summary ====="

TMP_SUPPORT="results/consensus_summit10_l200/summary/ecoli_summit10_l200_d2_multiinter_support_summary.tmp.tsv"
SUPPORT_SUMMARY="results/consensus_summit10_l200/summary/ecoli_summit10_l200_d2_multiinter_support_summary.tsv"

rm -f "$TMP_SUPPORT" "$SUPPORT_SUMMARY"

awk -v strand="+" 'NR>1 {count[$4]++} END {for (k in count) print strand "\t" k "\t" count[k]}' \
    results/consensus_summit10_l200/ecoli_plus.summit10.l200.d2.multiinter.tsv >> "$TMP_SUPPORT"

awk -v strand="-" 'NR>1 {count[$4]++} END {for (k in count) print strand "\t" k "\t" count[k]}' \
    results/consensus_summit10_l200/ecoli_minus.summit10.l200.d2.multiinter.tsv >> "$TMP_SUPPORT"

{
    echo -e "strand\tsupport_count\tn_intervals"
    sort -k1,1 -k2,2n "$TMP_SUPPORT"
} > "$SUPPORT_SUMMARY"

rm -f "$TMP_SUPPORT"

cat "$SUPPORT_SUMMARY"

echo
echo "===== support_count >= 2 fragments ====="

awk 'BEGIN{OFS="\t"} NR>1 && $4>=2 {print $1,$2,$3,$4,".","+"}' \
    results/consensus_summit10_l200/ecoli_plus.summit10.l200.d2.multiinter.tsv \
    > results/consensus_summit10_l200/ecoli_plus.summit10.l200.d2.support_ge2.fragments.bed

awk 'BEGIN{OFS="\t"} NR>1 && $4>=2 {print $1,$2,$3,$4,".","-"}' \
    results/consensus_summit10_l200/ecoli_minus.summit10.l200.d2.multiinter.tsv \
    > results/consensus_summit10_l200/ecoli_minus.summit10.l200.d2.support_ge2.fragments.bed

cat \
    results/consensus_summit10_l200/ecoli_plus.summit10.l200.d2.support_ge2.fragments.bed \
    results/consensus_summit10_l200/ecoli_minus.summit10.l200.d2.support_ge2.fragments.bed \
    | sort -k1,1 -k2,2n -k3,3n \
    > results/consensus_summit10_l200/ecoli_summit10_l200_d2.support_ge2.fragments.combined.bed

echo -n "support>=2 fragments: "
wc -l < results/consensus_summit10_l200/ecoli_summit10_l200_d2.support_ge2.fragments.combined.bed

echo
echo "===== merge adjacent support_count >= 2 fragments into consensus events ====="

bedtools merge -s \
    -i results/consensus_summit10_l200/ecoli_summit10_l200_d2.support_ge2.fragments.combined.bed \
    -c 4,6 \
    -o max,distinct \
    | awk 'BEGIN{OFS="\t"} {print $1,$2,$3,"summit10_l200_consensus_event_"NR,$4,$5}' \
    > results/consensus_summit10_l200/ecoli_summit10_l200_d2.support_ge2.events.merged.bed

echo -n "merged consensus events: "
wc -l < results/consensus_summit10_l200/ecoli_summit10_l200_d2.support_ge2.events.merged.bed

echo
echo "===== length distribution: support>=2 fragments ====="

awk 'BEGIN{OFS="\t"}
{
    len=$3-$2
    total++
    if (len==1) bin="1 bp"
    else if (len>=2 && len<=5) bin="2-5 bp"
    else if (len>=6 && len<=10) bin="6-10 bp"
    else if (len>=11 && len<=20) bin="11-20 bp"
    else if (len>=21 && len<=50) bin="21-50 bp"
    else if (len>=51 && len<=100) bin="51-100 bp"
    else if (len>=101 && len<=200) bin="101-200 bp"
    else bin=">200 bp"
    count[bin]++
}
END{
    print "bin","n_intervals","percent"
    split("1 bp|2-5 bp|6-10 bp|11-20 bp|21-50 bp|51-100 bp|101-200 bp|>200 bp", order, "|")
    for (i=1; i<=8; i++) {
        b=order[i]
        n=count[b]+0
        pct=(total>0 ? 100*n/total : 0)
        printf "%s\t%d\t%.2f%%\n", b, n, pct
    }
    printf "total\t%d\t100.00%%\n", total
}' results/consensus_summit10_l200/ecoli_summit10_l200_d2.support_ge2.fragments.combined.bed \
    > results/consensus_summit10_l200/summary/ecoli_summit10_l200_d2.support_ge2.fragments.length_distribution.tsv

cat results/consensus_summit10_l200/summary/ecoli_summit10_l200_d2.support_ge2.fragments.length_distribution.tsv

echo
echo "===== length distribution: merged consensus events ====="

awk 'BEGIN{OFS="\t"}
{
    len=$3-$2
    total++
    if (len==1) bin="1 bp"
    else if (len>=2 && len<=5) bin="2-5 bp"
    else if (len>=6 && len<=10) bin="6-10 bp"
    else if (len>=11 && len<=20) bin="11-20 bp"
    else if (len>=21 && len<=50) bin="21-50 bp"
    else if (len>=51 && len<=100) bin="51-100 bp"
    else if (len>=101 && len<=200) bin="101-200 bp"
    else bin=">200 bp"
    count[bin]++
}
END{
    print "bin","n_events","percent"
    split("1 bp|2-5 bp|6-10 bp|11-20 bp|21-50 bp|51-100 bp|101-200 bp|>200 bp", order, "|")
    for (i=1; i<=8; i++) {
        b=order[i]
        n=count[b]+0
        pct=(total>0 ? 100*n/total : 0)
        printf "%s\t%d\t%.2f%%\n", b, n, pct
    }
    printf "total\t%d\t100.00%%\n", total
}' results/consensus_summit10_l200/ecoli_summit10_l200_d2.support_ge2.events.merged.bed \
    > results/consensus_summit10_l200/summary/ecoli_summit10_l200_d2.support_ge2.events.length_distribution.tsv

cat results/consensus_summit10_l200/summary/ecoli_summit10_l200_d2.support_ge2.events.length_distribution.tsv

echo
echo "All summit10 l200 consensus analysis finished."
