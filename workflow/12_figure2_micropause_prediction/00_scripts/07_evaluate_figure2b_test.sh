#!/usr/bin/env bash
#SBATCH --job-name=figure2b_test
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ai first}"
[[ "${CONDA_PREFIX##*/}" == "ai" ]] || {
    echo "ERROR: Activate ai first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/12_figure2_micropause_prediction/00_scripts/07_evaluate_figure2b_test.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

ROOT="$MICROPAUSE_ROOT/workflow/12_figure2_micropause_prediction"

PYTHON="${CONDA_PREFIX:?Activate the ai environment first}/bin/python"

exec "$PYTHON" -B \
    "$ROOT/00_scripts/06_evaluate_figure2b_test.py"
