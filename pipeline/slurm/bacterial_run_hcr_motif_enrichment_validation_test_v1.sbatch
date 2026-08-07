#!/usr/bin/env bash
#SBATCH --job-name=bact_hcr_motif
#SBATCH --partition=bio
#SBATCH --time=02:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=/home/szhao/log/codex_jobs/bact_hcr_motif_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bact_hcr_motif_%j.err

set -eo pipefail

ROOT="/data/szhao_data/03_Bacterial/species/bsubtilis"
SCRIPT="${ROOT}/scripts/bacterial_hcr_motif_enrichment_validation_test_v1.py"
FINAL="${ROOT}/results/cross_species_cnn_interpretation/hcr_motif_enrichment_validation_test_v1"
WORK="${FINAL}.work"
AI_ENV=/data/szhao_data/software/miniconda3/envs/ai
MEME_ENV=/data/szhao_data/software/miniconda3/envs/meme
RUN_PY=${AI_ENV}/bin/python

test -f "${SCRIPT}"
test ! -L "${SCRIPT}"
test ! -e "${FINAL}"
test ! -e "${WORK}"
test -x "${MEME_ENV}/bin/streme"
test -x "${MEME_ENV}/bin/tomtom"
test -x "${RUN_PY}"

export PYTHONHASHSEED=42
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate "${AI_ENV}"

"${RUN_PY}" -u "${SCRIPT}" --slurm-job-id "${SLURM_JOB_ID}"
