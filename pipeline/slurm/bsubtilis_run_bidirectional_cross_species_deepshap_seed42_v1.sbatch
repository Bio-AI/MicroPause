#!/usr/bin/env bash
#SBATCH --job-name=bact_cross_dshap
#SBATCH --partition=bio
#SBATCH --array=0-1%1
#SBATCH --time=08:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --output=/home/szhao/log/codex_jobs/bact_cross_dshap_%A_%a.out
#SBATCH --error=/home/szhao/log/codex_jobs/bact_cross_dshap_%A_%a.err

set -eo pipefail

ROOT="/data/szhao_data/03_Bacterial/species/bsubtilis"
SCRIPT="${ROOT}/scripts/bsubtilis_bidirectional_cross_species_deepshap_seed42_v1.py"
OUTROOT="${ROOT}/results/cross_species_cnn_interpretation/deepshap_bidirectional_seed42_v1"

test -f "${SCRIPT}"
test ! -L "${SCRIPT}"
test ! -L "${ROOT}/results"
if [[ -e "${OUTROOT}" && -L "${OUTROOT}" ]]; then
    echo "ERROR: refusing symlink output root" >&2
    exit 1
fi

export PYTHONHASHSEED=42
export PYTHONNOUSERSITE=1
export NUMBA_CACHE_DIR=/data/szhao_data/software/numba_cache_codex
export MPLCONFIGDIR=/data/szhao_data/software/matplotlib_cache_codex
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai
set -u

python -u "${SCRIPT}" --task-id "${SLURM_ARRAY_TASK_ID}"
