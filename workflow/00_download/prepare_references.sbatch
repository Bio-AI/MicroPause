#!/usr/bin/env bash
#SBATCH --job-name=pause_reference
#SBATCH --partition=bio
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/szhao/log/codex_jobs/pause_reference_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/pause_reference_%j.err

set -euo pipefail

project=/data/szhao_data/03_xijun
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan

fetch_reference() {
    local species=$1 accession=$2 prefix=$3 annotation_format=$4
    local outdir=${project}/02_reference/${species}
    mkdir -p "$outdir"
    efetch -db nucleotide -id "$accession" -format fasta > "${outdir}/${prefix}.fna"
    efetch -db nucleotide -id "$accession" -format "$annotation_format" > "${outdir}/${prefix}.${annotation_format}"
    samtools faidx "${outdir}/${prefix}.fna"
    bowtie2-build --threads "$SLURM_CPUS_PER_TASK" "${outdir}/${prefix}.fna" "${outdir}/${prefix}"
}

fetch_reference ecoli NC_000913.3 ecoli_MG1655_NC_000913.3 gff
fetch_reference bsubtilis NC_000964.3 bsubtilis_168_NC_000964.3 gff3
printf 'PASS\n' > "${project}/02_reference/REFERENCE_COMPLETE"
