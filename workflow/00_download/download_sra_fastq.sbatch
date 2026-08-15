#!/usr/bin/env bash
#SBATCH --job-name=pause_download
#SBATCH --partition=bio
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --array=1-9%2
#SBATCH --output=/home/szhao/log/codex_jobs/pause_download_%A_%a.out
#SBATCH --error=/home/szhao/log/codex_jobs/pause_download_%A_%a.err

set -euo pipefail

project=/data/szhao_data/03_xijun
sample_table=${project}/01_metadata/samples/formal_samples.tsv
row=$(awk -F '\t' -v n=$((SLURM_ARRAY_TASK_ID + 1)) 'NR==n {print}' "$sample_table")
IFS=$'\t' read -r species accession sample_label assay trim_profile include_mainline <<< "$row"

[[ "$include_mainline" == 1 ]] || { echo "Excluded sample: $accession" >&2; exit 2; }

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan

sra_dir=${project}/04_data/00_sra/${species}
fastq_dir=${project}/04_data/01_fastq/${species}
work_dir=${SLURM_TMPDIR:-/tmp}/${accession}
mkdir -p "$sra_dir" "$fastq_dir" "$work_dir"

prefetch "$accession" --output-directory "$work_dir"
sra_source=$(find "$work_dir" -type f -name "${accession}.sra" -print -quit)
[[ -n "$sra_source" ]] || { echo "SRA file not found for $accession" >&2; exit 3; }
cp --preserve=timestamps "$sra_source" "${sra_dir}/${accession}.sra"

fasterq-dump "${sra_dir}/${accession}.sra" --threads "$SLURM_CPUS_PER_TASK" --outdir "$work_dir"
fastq_source=$(find "$work_dir" -maxdepth 1 -type f \( -name "${accession}.fastq" -o -name "${accession}_1.fastq" \) -print -quit)
[[ -n "$fastq_source" ]] || { echo "FASTQ file not found for $accession" >&2; exit 4; }
pigz -p "$SLURM_CPUS_PER_TASK" -c "$fastq_source" > "${fastq_dir}/${accession}.fastq.gz"
gzip -t "${fastq_dir}/${accession}.fastq.gz"

printf 'PASS\n' > "${fastq_dir}/${accession}.DOWNLOAD_COMPLETE"
