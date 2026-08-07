#!/bin/bash
#SBATCH --job-name=bsub_cnn201_ms
#SBATCH --array=1-2
#SBATCH --time=12:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_cnn201_ms_%A_%a.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_cnn201_ms_%A_%a.err

set -eo pipefail

BASE=/data/szhao_data/03_Bacterial/species/bsubtilis
SCRIPT="${BASE}/scripts/bsubtilis_train_cnn201_strict500_seed1_2_v1.py"
SEED="${SLURM_ARRAY_TASK_ID}"
FINAL="${BASE}/results/model_cnn/seqonly201_strict500_seed${SEED}_v1"
WORK="${FINAL}.work_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

if [[ "${SEED}" != "1" && "${SEED}" != "2" ]]; then
  echo "Unexpected array seed: ${SEED}" >&2
  exit 2
fi
test -f "${SCRIPT}"
test ! -L "${SCRIPT}"
test ! -e "${WORK}"
test ! -e "${FINAL}"
mkdir -p "${BASE}/results/model_cnn"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export CNN_MODEL_SEED="${SEED}"

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

python -u "${SCRIPT}" \
  --workdir "${WORK}" \
  --final-outdir "${FINAL}"
