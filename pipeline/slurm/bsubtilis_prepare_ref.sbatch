#!/bin/bash
#SBATCH --job-name=bsub_ref
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_ref_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_ref_%j.err

set -euo pipefail

PROJECT=/data/szhao_data/03_Bacterial/species/bsubtilis
REFDIR=${PROJECT}/ref
ACCESSION=NC_000964.3
PREFIX=${REFDIR}/bsubtilis_168_${ACCESSION}

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan

mkdir -p "${REFDIR}" /home/szhao/log/codex_jobs

FASTA=${PREFIX}.fna
GFF=${PREFIX}.gff3

echo "Start reference preparation: $(date)"
echo "Project: ${PROJECT}"
echo "Accession: ${ACCESSION}"
echo "Prefix: ${PREFIX}"

if [ ! -s "${FASTA}" ]; then
    echo "Downloading FASTA..."
    curl -L -sS \
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=${ACCESSION}&rettype=fasta&retmode=text" \
        -o "${FASTA}"
fi

if [ ! -s "${GFF}" ]; then
    echo "Downloading GFF3..."
    curl -L -sS \
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=${ACCESSION}&rettype=gff3&retmode=text" \
        -o "${GFF}"
fi

echo "FASTA head:"
head -n 3 "${FASTA}"
echo "GFF head:"
head -n 5 "${GFF}" || true

echo "Index FASTA..."
samtools faidx "${FASTA}"

if [ ! -s "${PREFIX}.1.bt2" ]; then
    echo "Build bowtie2 index..."
    bowtie2-build --threads "${SLURM_CPUS_PER_TASK}" "${FASTA}" "${PREFIX}"
fi

echo "Reference files:"
ls -lh "${REFDIR}"
echo "Finished reference preparation: $(date)"
