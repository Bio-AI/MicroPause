#!/bin/bash
#SBATCH --job-name=rf_valid_ctrl
#SBATCH --output=/home/szhao/log/codex_jobs/rf_valid_ctrl_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/rf_valid_ctrl_%j.err
#SBATCH --time=08:00:00
#SBATCH --mem=48G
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

echo "Starting E. coli RF validity controls (kmer345_only / no_dnashape / shape_only / gc_only_baseline / label_shuffle / full_oob_check): $(date)"
echo "host: $(hostname)"
echo "conda_prefix: ${CONDA_PREFIX}"
echo "slurm_job_id: ${SLURM_JOB_ID}"
echo "cpus: ${SLURM_CPUS_PER_TASK}"
python /data/szhao_data/03_Bacterial/scripts/codex_train_rf_validity_controls_strict500_seed42_v1.py
echo "Finished E. coli RF validity controls: $(date)"
