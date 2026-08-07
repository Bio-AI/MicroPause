#!/bin/bash
#SBATCH --job-name=bsub_cnn201_s42
#SBATCH --time=12:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_cnn201_s42_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_cnn201_s42_%j.err

set -eo pipefail

BASE=/data/szhao_data/03_Bacterial/species/bsubtilis
SCRIPT="${BASE}/scripts/bsubtilis_train_cnn201_strict500_seed42_v1.py"
FINAL="${BASE}/results/model_cnn/seqonly201_strict500_seed42_v1"
WORK="${FINAL}.work_${SLURM_JOB_ID}"

test -f "${SCRIPT}"
test ! -L "${SCRIPT}"
test ! -e "${WORK}"
test ! -e "${FINAL}"
mkdir -p "${BASE}/results/model_cnn"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

python -u "${SCRIPT}" \
  --workdir "${WORK}" \
  --final-outdir "${FINAL}"
