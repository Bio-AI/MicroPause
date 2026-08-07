#!/bin/bash
#SBATCH --job-name=ecoli_rf2s
#SBATCH --output=/home/szhao/log/codex_jobs/ecoli_rf2s_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/ecoli_rf2s_%j.err
#SBATCH --time=06:00:00
#SBATCH --mem=40G
#SBATCH --cpus-per-task=8

set -eo pipefail

mkdir -p /home/szhao/log/codex_jobs
cd /data/szhao_data/03_Bacterial

export PYTHONHASHSEED=42
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai

echo "Starting E. coli full feature RF v2 dnashape strict500: $(date)"
echo "host: $(hostname)"
echo "conda_prefix: ${CONDA_PREFIX}"
echo "slurm_job_id: ${SLURM_JOB_ID}"
echo "cpus: ${SLURM_CPUS_PER_TASK}"
python /data/szhao_data/03_Bacterial/scripts/codex_train_full_feature_rf_v2_dnashape_strict500.py
echo "Finished E. coli full feature RF v2 dnashape strict500: $(date)"
