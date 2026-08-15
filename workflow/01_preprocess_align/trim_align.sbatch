#!/usr/bin/env bash
#SBATCH --job-name=pause_trim_align
#SBATCH --partition=bio
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --array=1-9%2
#SBATCH --output=/home/szhao/log/codex_jobs/pause_trim_align_%A_%a.out
#SBATCH --error=/home/szhao/log/codex_jobs/pause_trim_align_%A_%a.err

set -euo pipefail

project=/data/szhao_data/03_xijun
sample_table=${project}/01_metadata/samples/formal_samples.tsv
row=$(awk -F '\t' -v n=$((SLURM_ARRAY_TASK_ID + 1)) 'NR==n {print}' "$sample_table")
IFS=$'\t' read -r species accession sample_label assay trim_profile include_mainline <<< "$row"
[[ "$include_mainline" == 1 ]] || { echo "Excluded sample: $accession" >&2; exit 2; }

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan

raw=${project}/04_data/01_fastq/${species}/${accession}.fastq.gz
trimmed=${project}/04_data/02_trimmed_fastq/${species}/${accession}.trimmed.fastq.gz
bam=${project}/04_data/03_bam/${species}/${accession}.trimmed.sorted.bam
mkdir -p "$(dirname "$trimmed")" "$(dirname "$bam")"

case "$trim_profile" in
  ecoli_linker)
    cutadapt -j "$SLURM_CPUS_PER_TASK" -n 2 \
      -g NCCGACGATCATTGATGGTGCCTACAG \
      -a AGATCGGAAGAGCACACGTCTGAACTCCA \
      -a TCGTATGCCGTCTTCTGCTTG \
      -a ATCGTATGCCGTCTTCTGCTTG \
      -O 8 -m 18 -o "$trimmed" "$raw"
    index=${project}/02_reference/ecoli/ecoli_MG1655_NC_000913.3
    bowtie2_args=(--very-sensitive)
    ;;
  bsubtilis_netseq)
    cutadapt -j "$SLURM_CPUS_PER_TASK" -n 2 \
      -a TCGTATGCCGTCTTCTGCTTG -a ATCGTATGCCGTCTTCTGCTTG \
      -O 8 -m 18 -o "$trimmed" "$raw"
    index=${project}/02_reference/bsubtilis/bsubtilis_168_NC_000964.3
    bowtie2_args=(--very-sensitive)
    ;;
  bsubtilis_cut5_6)
    cutadapt -j "$SLURM_CPUS_PER_TASK" -u 6 -n 2 \
      -a AGATCGGAAGAGCACACGTCTGAACTCCAGTCAC \
      -O 8 -m 12 -o "$trimmed" "$raw"
    index=${project}/02_reference/bsubtilis/bsubtilis_168_NC_000964.3
    bowtie2_args=(--end-to-end -D 20 -R 3 -N 1 -L 10 -i S,1,0.50)
    ;;
  *) echo "Unknown trim profile: $trim_profile" >&2; exit 3 ;;
esac

bowtie2 "${bowtie2_args[@]}" -p "$SLURM_CPUS_PER_TASK" -x "$index" -U "$trimmed" 2> "${bam%.bam}.bowtie2.log" |
  samtools sort -@ "$SLURM_CPUS_PER_TASK" -o "$bam" -
samtools index -@ "$SLURM_CPUS_PER_TASK" "$bam"
samtools quickcheck -v "$bam"
samtools flagstat -@ "$SLURM_CPUS_PER_TASK" "$bam" > "${bam%.bam}.flagstat.txt"
printf 'PASS\n' > "${bam%.bam}.ALIGNMENT_COMPLETE"
