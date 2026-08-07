#!/bin/bash
#SBATCH --job-name=extract_3end
#SBATCH --output=logs/extract_3end_%j.log
#SBATCH --time=01:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1

set -euo pipefail

cd /data/szhao_data/03_Bacterial

SAMPLES=(
SRR1232430
SRR1603659
SRR24324338
SRR24324339
SRR24324340
)

for S in "${SAMPLES[@]}"; do
    BAM="${S}/${S}.trimmed.sorted.bam"
    OUT="${S}/${S}.trimmed.RNAstrand.3end.paraclu_input.tsv"

    echo "Processing ${S}"
    python scripts/extract_3end_paraclu_input_ecoli.py "$BAM" "$OUT" 10
    echo "Done ${S}: ${OUT}"
done
