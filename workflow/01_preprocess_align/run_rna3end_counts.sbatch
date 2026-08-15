#!/usr/bin/env bash
#SBATCH --job-name=pause_3end
#SBATCH --partition=bio
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --array=1-9%3
#SBATCH --output=/home/szhao/log/codex_jobs/pause_3end_%A_%a.out
#SBATCH --error=/home/szhao/log/codex_jobs/pause_3end_%A_%a.err

set -euo pipefail
project=/data/szhao_data/03_xijun
sample_table=${project}/01_metadata/samples/formal_samples.tsv
row=$(awk -F '\t' -v n=$((SLURM_ARRAY_TASK_ID + 1)) 'NR==n {print}' "$sample_table")
IFS=$'\t' read -r species accession sample_label assay trim_profile include_mainline <<< "$row"

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan

bam=${project}/04_data/03_bam/${species}/${accession}.trimmed.sorted.bam
outdir=${project}/04_data/04_pause_sites/${species}/rna3end_counts
mkdir -p "$outdir"
python "${project}/03_workflow/01_preprocess_align/extract_rna3end_counts.py" \
  --bam "$bam" \
  --output "${outdir}/${accession}.rna3end.counts.tsv.gz" \
  --qc "${outdir}/${accession}.rna3end.mapq10.qc.tsv" \
  --mapq 10
printf 'PASS\n' > "${outdir}/${accession}.RNA3END_COMPLETE"
