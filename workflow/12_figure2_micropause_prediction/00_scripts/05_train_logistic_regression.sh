#!/usr/bin/env bash
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ai first}"
[[ "${CONDA_PREFIX##*/}" == "ai" ]] || {
    echo "ERROR: Activate ai first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/12_figure2_micropause_prediction/00_scripts/05_train_logistic_regression.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

ROOT="$MICROPAUSE_ROOT/workflow/12_figure2_micropause_prediction"
SCRIPT="$ROOT/00_scripts/05_train_logistic_regression.sh"
PYTHON="$ROOT/00_scripts/04_train_logistic_regression.py"
PYTHON_BIN="${CONDA_PREFIX:?Activate the ai environment first}/bin/python"

RESULTS="$ROOT/03_logistic_regression_results"
LOGS="$RESULTS/00_logs"

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

validate_args() {
    [[ "$1" =~ ^(ecoli|bsub)$ ]] &&
    [[ "$2" =~ ^(51|101|201)$ ]]
}

submit_one() {
    local species="$1"
    local length="$2"

    if ! validate_args "$species" "$length"; then
        echo "ERROR: invalid species or length" >&2
        return 2
    fi

    local name="lr_${species}_L${length}"
    local outdir="$RESULTS/${species}_L${length}"

    if [[ -d "$outdir" ]] &&
       [[ -s "$outdir/best_model.joblib" ]] &&
       [[ -s "$outdir/validation_metrics.tsv" ]]; then
        echo "SKIP completed: $name"
        return 0
    fi

    local active
    active=$(squeue -u "$(id -un)" -h -o "%j")

    if grep -Fxq "$name" <<< "$active"; then
        echo "SKIP queued/running: $name"
        return 0
    fi

    if [[ -e "$outdir" ]]; then
        echo "ERROR: incomplete directory: $outdir" >&2
        return 1
    fi

    mkdir -p "$LOGS"

    local log="$LOGS/05_train_logistic_regression_${species}_L${length}_%j.log"

    local jobid
    jobid=$(sbatch --parsable --chdir="$MICROPAUSE_ROOT" --export=ALL \
        --job-name="$name" \
        --output="$log" \
        "$SCRIPT" "$species" "$length")

    echo "SUBMITTED: $name | JOBID=$jobid"
}

case "${1:-}" in
    submit-all)
        [[ $# -eq 1 ]] || exit 2

        for species in ecoli bsub; do
            for length in 51 101 201; do
                submit_one "$species" "$length"
            done
        done
        ;;

    submit-one)
        [[ $# -eq 3 ]] || exit 2
        submit_one "$2" "$3"
        ;;

    ecoli|bsub)
        [[ $# -eq 2 ]] || exit 2
        validate_args "$1" "$2" || exit 2

        [[ -n "${SLURM_JOB_ID:-}" ]] || {
            echo "ERROR: use submit-one or submit-all" >&2
            exit 2
        }

        exec "$PYTHON_BIN" -B "$PYTHON" \
            --species "$1" \
            --length "$2"
        ;;

    *)
        echo "Usage:"
        echo "  bash $SCRIPT submit-one ecoli 101"
        echo "  bash $SCRIPT submit-all"
        exit 2
        ;;
esac
