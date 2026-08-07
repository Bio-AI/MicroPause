#!/bin/bash
#SBATCH --job-name=consensus_s2
#SBATCH --output=logs/consensus_s2_%j.log
#SBATCH --time=00:30:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1

set -euo pipefail

cd /data/szhao_data/03_Bacterial

PLUS="results/consensus/ecoli_plus.multiinter.tsv"
MINUS="results/consensus/ecoli_minus.multiinter.tsv"
OUT="results/consensus/ecoli_consensus_support2.tsv"

{
    echo -e "chrom\tstart\tend\tstrand\tsupport_count\tscore\tsupporting_samples"

    awk -v strand="+" 'BEGIN{OFS="\t"} NR>1 && $4>=2 {
        score = 0.1 + (($4 - 2) / 3) * 0.9
        printf "%s\t%s\t%s\t%s\t%s\t%.1f\t%s\n", $1,$2,$3,strand,$4,score,$5
    }' "$PLUS"

    awk -v strand="-" 'BEGIN{OFS="\t"} NR>1 && $4>=2 {
        score = 0.1 + (($4 - 2) / 3) * 0.9
        printf "%s\t%s\t%s\t%s\t%s\t%.1f\t%s\n", $1,$2,$3,strand,$4,score,$5
    }' "$MINUS"

} > "$OUT"

echo "Consensus file:"
ls -lh "$OUT"

echo "Total consensus intervals:"
awk 'NR>1{n++} END{print n}' "$OUT"

echo "Score distribution:"
awk 'NR>1{count[$5"\t"$6]++} END{for(k in count) print k"\t"count[k]}' "$OUT" | sort -k1,1n
