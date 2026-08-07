#!/bin/bash
#SBATCH --job-name=pcr_dup_diag1
#SBATCH --output=/home/szhao/log/codex_jobs/pcr_dup_diag1_%j.log
#SBATCH --time=03:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4

set -euo pipefail

mkdir -p /home/szhao/log/codex_jobs
cd /data/szhao_data/03_Bacterial

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan

command -v samtools >/dev/null 2>&1 || { echo "ERROR: samtools not found in env ruiyan"; exit 1; }
samtools --version | head -1
echo "python: $(command -v python3)"

OUTDIR=results/qc_pcr_duplicate_diagnostic_v1
mkdir -p "$OUTDIR/bam" "$OUTDIR/position_counts"

SAMPLES="SRR1232430 SRR1603659 SRR24324338 SRR24324339 SRR24324340"

SUMMARY="$OUTDIR/pcr_duplicate_summary_v2.tsv"
echo -e "sample\ttotal_reads\tmapped_reads\tduplicate_reads\tduplicate_rate_pct" > "$SUMMARY"

for s in $SAMPLES; do
  BAM="${s}/${s}.trimmed.sorted.bam"
  MARKDUP_BAM="$OUTDIR/bam/${s}.markdup.bam"
  POS_TSV="$OUTDIR/position_counts/${s}.pos3end_dup_counts.tsv"

  if [ ! -f "$BAM" ]; then
    echo "ERROR: missing BAM for $s ($BAM)"; exit 1
  fi

  echo "===== Processing $s: $(date) ====="

  if [ -f "$MARKDUP_BAM" ]; then
    echo "  markdup.bam already exists for $s, skipping markdup regeneration"
  else
    samtools sort -@ 4 -n -o "$OUTDIR/${s}.namesorted.bam" "$BAM"
    samtools fixmate -@ 4 -m "$OUTDIR/${s}.namesorted.bam" "$OUTDIR/${s}.fixmate.bam"
    samtools sort -@ 4 -o "$OUTDIR/${s}.fixmate.sorted.bam" "$OUTDIR/${s}.fixmate.bam"
    samtools markdup -@ 4 -s "$OUTDIR/${s}.fixmate.sorted.bam" "$MARKDUP_BAM" \
        2> "$OUTDIR/${s}.markdup.stats.txt"
    samtools index "$MARKDUP_BAM"
    # 清理大号中间文件，保留 markdup.bam 本体（这次不中途删除它）
    rm -f "$OUTDIR/${s}.namesorted.bam" "$OUTDIR/${s}.fixmate.bam" "$OUTDIR/${s}.fixmate.sorted.bam"
  fi

  samtools flagstat "$MARKDUP_BAM" > "$OUTDIR/${s}.flagstat.txt"

  TOTAL=$(awk 'NR==1{print $1}' "$OUTDIR/${s}.flagstat.txt")
  MAPPED=$(awk '/ mapped \(/{print $1; exit}' "$OUTDIR/${s}.flagstat.txt")
  DUP=$(awk '/ duplicates$/{print $1; exit}' "$OUTDIR/${s}.flagstat.txt")
  RATE=$(python3 -c "print(round(100*${DUP}/${MAPPED}, 4))")
  echo -e "${s}\t${TOTAL}\t${MAPPED}\t${DUP}\t${RATE}" >> "$SUMMARY"

  echo "  Extracting per-position 3'end total/duplicate counts for $s"
  python3 scripts/count_3end_with_dup_ecoli.py "$MARKDUP_BAM" "$POS_TSV" 10
  gzip -f "$POS_TSV"

  echo "  Done ${s}: $(date)"
done

echo "===== DONE ====="
cat "$SUMMARY"
