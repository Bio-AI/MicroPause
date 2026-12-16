#!/usr/bin/env bash
#SBATCH --job-name=mp_shap_qc
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=workflow/13_figure3_micropause_interpretation/01_deepshap_qc/00_logs/02_test_deepshap_%j.log
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ai first}"
[[ "${CONDA_PREFIX##*/}" == "ai" ]] || {
    echo "ERROR: Activate ai first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/13_figure3_micropause_interpretation/00_scripts/02_test_deepshap.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS=1

ROOT="$MICROPAUSE_ROOT/workflow"
WORK="$ROOT/13_figure3_micropause_interpretation"

ENV="${MICROPAUSE_CONDA_ENVS:-$(dirname "${CONDA_PREFIX:?Activate ai first}")}"

AI="$ENV/ai/bin/python"
TANGER="$ENV/tangermeme/bin/python"

SCRIPT="$WORK/00_scripts/01_test_deepshap.py"

cd "$WORK"

echo "===== Software check ====="

"$AI" -B -c \
'import torch, shap; print("PyTorch:", torch.__version__); print("SHAP:", shap.__version__)'

"$TANGER" -B -c \
'import torch, tangermeme, pandas, sklearn; print("PyTorch:", torch.__version__); print("Tangermeme:", tangermeme.__version__)'

echo
echo "===== Tangermeme attribution pilot ====="

"$TANGER" -u -B "$SCRIPT" \
    --engine tangermeme

echo
echo "===== SHAP implementation comparison ====="

"$AI" -u -B "$SCRIPT" \
    --engine shap

echo
echo "===== Background stability comparison ====="

"$AI" -u -B "$SCRIPT" \
    --engine compare

echo
echo "FIGURE 3 DEEPSHAP PILOT JOB PASS"
