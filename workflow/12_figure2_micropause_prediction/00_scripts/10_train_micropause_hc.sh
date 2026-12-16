#!/usr/bin/env bash
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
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
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/12_figure2_micropause_prediction/00_scripts/10_train_micropause_hc.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

ROOT="$MICROPAUSE_ROOT/workflow/12_figure2_micropause_prediction"
SCRIPT="$ROOT/00_scripts/10_train_micropause_hc.sh"
PROGRAM="$ROOT/00_scripts/09_train_micropause_hc.py"
PYTHON="${CONDA_PREFIX:?Activate the ai environment first}/bin/python"
RESULTS="$ROOT/06_figure2c_feature_ablation"
LOGDIR="$RESULTS/00_logs"

check() {
    [[ "$1" =~ ^(ecoli|bsub)$ && "$2" =~ ^[123]$ ]]
}

submit_one() {
    local species="$1"
    local seed="$2"

    check "$species" "$seed" || {
        echo "ERROR: invalid species or seed" >&2
        return 2
    }

    local name="mp_hc_${species}_L101_s${seed}"
    local out="$RESULTS/${species}_L101_seed${seed}"

    local jobs
    jobs=$(squeue -u "$(id -un)" -h -o "%j")

    if grep -Fxq "$name" <<< "$jobs"; then
        echo "SKIP queued/running: $name"
        return 0
    fi

    if [[ -d "$out" ]]; then
        local complete=1

        for f in \
            best_model.pt \
            best_validation_predictions.tsv.gz \
            training_history.tsv \
            validation_metrics.tsv
        do
            [[ -s "$out/$f" ]] || complete=0
        done

        if [[ "$complete" -eq 1 ]]; then
            echo "SKIP completed: $name"
            return 0
        fi

        echo "ERROR: incomplete directory: $out" >&2
        return 1
    fi

    mkdir -p "$LOGDIR"

    local jid
    jid=$(sbatch --parsable --chdir="$MICROPAUSE_ROOT" --export=ALL \
        --job-name="$name" \
        --output="$LOGDIR/10_train_micropause_hc_${species}_L101_seed${seed}_%j.log" \
        "$SCRIPT" "$species" "$seed")

    echo "SUBMITTED: $name | JOBID=$jid"
}

case "${1:-}" in
    submit-all)
        [[ $# -eq 1 ]] || exit 2

        for species in ecoli bsub; do
            for seed in 1 2 3; do
                submit_one "$species" "$seed"
            done
        done
        ;;

    submit-one)
        [[ $# -eq 3 ]] || exit 2
        submit_one "$2" "$3"
        ;;

    ecoli|bsub)
        [[ $# -eq 2 ]] || exit 2
        check "$1" "$2" || exit 2

        [[ -n "${SLURM_JOB_ID:-}" ]] || {
            echo "ERROR: submit through Slurm" >&2
            exit 2
        }

        exec "$PYTHON" -B "$PROGRAM" \
            --species "$1" \
            --seed "$2"
        ;;

    *)
        echo "Usage:"
        echo "  bash $SCRIPT submit-one ecoli 1"
        echo "  bash $SCRIPT submit-all"
        exit 2
        ;;
esac
