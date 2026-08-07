#!/usr/bin/env bash
#SBATCH --job-name=bsub_tfprep
#SBATCH --time=04:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_tfprep_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_tfprep_%j.err

set -eo pipefail

ROOT="/data/szhao_data/03_Bacterial/species/bsubtilis"
SCRIPT="${ROOT}/scripts/bsubtilis_prepare_tfmodisco_inputs_deepshap_hypothetical_v1.py"
FORMAL="${ROOT}/results/model_cnn/seqonly201_strict500_seed42_v1/deepshap_formal_val_test_v1"
FINAL="${FORMAL}/tfmodisco_inputs_hypothetical_v1"
WORK="${FORMAL}/tfmodisco_inputs_hypothetical_v1.work"

test -f "${SCRIPT}"
test ! -L "${SCRIPT}"
test -d "${FORMAL}"
test ! -L "${FORMAL}"
test ! -e "${FINAL}"
if [[ -e "${WORK}" && -L "${WORK}" ]]; then
    echo "ERROR: refusing symlink TF-MoDISco input work directory" >&2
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

python -u "${SCRIPT}" --workdir "${WORK}" --final-outdir "${FINAL}"
