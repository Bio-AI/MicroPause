#!/usr/bin/env bash
#SBATCH --job-name=bact_tree_audit
#SBATCH --partition=bio
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --output=/home/szhao/log/codex_jobs/codex_project_structure_audit_v1_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/codex_project_structure_audit_v1_%j.err

set -euo pipefail
/data/szhao_data/software/miniconda3/bin/python \
  /data/szhao_data/03_Bacterial/scripts/codex_project_structure_audit_v1.py
