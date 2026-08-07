#!/usr/bin/env bash
#SBATCH --job-name=bact_cross_corev2
#SBATCH --partition=bio
#SBATCH --time=04:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=/home/szhao/log/codex_jobs/bact_cross_corev2_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bact_cross_corev2_%j.err

set -eo pipefail

ROOT="/data/szhao_data/03_Bacterial/species/bsubtilis"
SCRIPT="${ROOT}/scripts/bsubtilis_cross_species_pattern_conservation_core_shift_v2.py"
SUPPORT="${ROOT}/scripts/bsubtilis_cross_species_pattern_conservation_position_sensitive_v1.py"
FINAL="${ROOT}/results/cross_species_cnn_interpretation/pattern_conservation_core_shift_v2"
WORK="${FINAL}.work"
ENV_PREFIX=/data/szhao_data/software/miniconda3/envs/tfmodisco
CACHE_ROOT=/data/szhao_data/software/cache_codex_tfmodisco

test -f "${SCRIPT}"
test ! -L "${SCRIPT}"
test -f "${SUPPORT}"
test ! -L "${SUPPORT}"
test ! -e "${FINAL}"
test ! -e "${WORK}"
test -f "${ENV_PREFIX}/.codex_modisco_2.5.2_complete"

export PYTHONHASHSEED=42
export PYTHONNOUSERSITE=1
export XDG_CACHE_HOME="${CACHE_ROOT}/xdg"
export NUMBA_CACHE_DIR="${CACHE_ROOT}/numba"
export MPLCONFIGDIR="${CACHE_ROOT}/matplotlib"
export TMPDIR="${CACHE_ROOT}/tmp"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "${XDG_CACHE_HOME}" "${NUMBA_CACHE_DIR}" "${MPLCONFIGDIR}" "${TMPDIR}"
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PREFIX}"

python -u "${SCRIPT}" --slurm-job-id "${SLURM_JOB_ID}"
