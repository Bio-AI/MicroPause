#!/bin/bash
#SBATCH --job-name=ecoli_perm
#SBATCH --output=/home/szhao/log/codex_jobs/ecoli_perm_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/ecoli_perm_%j.err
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

echo "Starting E. coli strict500 RF group permutation importance: $(date)"
echo "host: $(hostname)"
echo "conda_prefix: ${CONDA_PREFIX}"
echo "slurm_job_id: ${SLURM_JOB_ID}"
echo "cpus: ${SLURM_CPUS_PER_TASK}"
python /data/szhao_data/03_Bacterial/scripts/codex_group_permutation_importance_strict500_rf.py
echo "Finished E. coli strict500 RF group permutation importance: $(date)"
