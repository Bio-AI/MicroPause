#!/bin/bash
#SBATCH --job-name=ecoli_fig6_v3
#SBATCH --time=00:30:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/ecoli_fig6_consensus_v3_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/ecoli_fig6_consensus_v3_%j.err

set -euo pipefail

PYTHON=/data/szhao_data/software/miniconda3/envs/ai/bin/python
SCRIPT=/data/szhao_data/03_Bacterial/scripts/codex_compare_ecoli_pause_consensus_figure6_v3.py
INPUT_ROOT=/data/szhao_data/03_Bacterial/results/model_input/shared_summit_201bp_stratified_all_negative_v1
FULL_TSV=${INPUT_ROOT}/ecoli_shared_summit_posneg201_matched.tsv
STRICT_TSV=${INPUT_ROOT}/splits/block50kb_seed42_strict500_frozen/ecoli_posneg201.strict500_frozen.tsv
OUT_ROOT=/data/szhao_data/03_Bacterial/results/model_interpretation/figure6_ecoli_pause_consensus_shared_summit_v3

echo "START_TIME=$(date -Iseconds)"
echo "HOST=$(hostname)"
echo "JOB_ID=${SLURM_JOB_ID:-NA}"
echo "OUT_ROOT=${OUT_ROOT}"

for required in "${PYTHON}" "${SCRIPT}" "${FULL_TSV}" "${STRICT_TSV}"
do
    if [[ ! -s "${required}" ]]; then
        echo "ERROR: required input missing or empty: ${required}" >&2
        exit 10
    fi
done

if [[ -e "${OUT_ROOT}" ]]; then
    echo "ERROR: versioned output already exists: ${OUT_ROOT}" >&2
    exit 11
fi

export MPLBACKEND=Agg
export PYTHONUTF8=1

"${PYTHON}" -c \
    "import matplotlib,numpy,pandas,scipy; print('IMPORTS_OK')"
"${PYTHON}" -m py_compile "${SCRIPT}"
"${PYTHON}" \
    "${SCRIPT}" \
    --full-tsv "${FULL_TSV}" \
    --strict-tsv "${STRICT_TSV}" \
    --out-root "${OUT_ROOT}"

test -s "${OUT_ROOT}/CONSENSUS_CHECK_COMPLETE"
test -s "${OUT_ROOT}/published_consensus_position_check.tsv"
test -s "${OUT_ROOT}/ecoli_pause_consensus_figure6_check.png"

echo "END_TIME=$(date -Iseconds)"
