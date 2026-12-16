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
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/12_figure2_micropause_prediction/00_scripts/03_train_micropause.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

ROOT="$MICROPAUSE_ROOT/workflow/12_figure2_micropause_prediction"
SCRIPT="$ROOT/00_scripts/03_train_micropause.sh"
PYTHON="$ROOT/00_scripts/02_train_micropause.py"
PYTHON_BIN="${CONDA_PREFIX:?Activate the ai environment first}/bin/python"

RESULTS="$ROOT/02_training_results"
LOGS="$RESULTS/00_logs"

submitted=0
skipped=0

validate_args() {
    local species="$1"
    local length="$2"
    local seed="$3"

    if [[ ! "$species" =~ ^(ecoli|bsub)$ ]] ||
       [[ ! "$length" =~ ^(51|101|201)$ ]] ||
       [[ ! "$seed" =~ ^(1|2|3)$ ]]; then
        echo "ERROR: invalid species, length or seed" >&2
        return 1
    fi
}

submit_one() {
    local species="$1"
    local length="$2"
    local seed="$3"

    validate_args "$species" "$length" "$seed"

    local jobname="mp_${species}_L${length}_s${seed}"
    local outdir="$RESULTS/${species}_L${length}_seed${seed}"

    # Skip only genuinely completed results.
    if [[ -d "$outdir" ]]; then
        local complete=1

        for file in \
            best_model.pt \
            training_history.tsv \
            validation_metrics.tsv \
            best_validation_predictions.tsv.gz
        do
            if [[ ! -s "$outdir/$file" ]]; then
                complete=0
            fi
        done

        if [[ "$complete" -eq 1 ]]; then
            echo "SKIP completed: $jobname"
            skipped=$((skipped + 1))
            return 0
        fi
    fi

    # Check jobs already queued or running.
    local active_jobs
    active_jobs=$(squeue -u "$(id -un)" -h -o "%j")

    if grep -Fxq "$jobname" <<< "$active_jobs"; then
        echo "SKIP queued/running: $jobname"
        skipped=$((skipped + 1))
        return 0
    fi

    # Never overwrite an incomplete existing result silently.
    if [[ -e "$outdir" ]]; then
        echo "ERROR: incomplete result directory: $outdir" >&2
        echo "Inspect this task before resubmitting." >&2
        return 1
    fi

    local log
    log="$LOGS/03_train_micropause_${species}_L${length}_seed${seed}_%j.log"

    local jobid

    if jobid=$(sbatch --parsable --chdir="$MICROPAUSE_ROOT" --export=ALL \
        --job-name="$jobname" \
        --output="$log" \
        "$SCRIPT" "$species" "$length" "$seed"); then

        echo "SUBMITTED: $jobname | JOBID=$jobid"
        submitted=$((submitted + 1))

    else
        echo "ERROR: Slurm submission failed for $jobname" >&2
        echo "Check squeue before retrying." >&2
        return 1
    fi
}

case "${1:-}" in

    submit-all)
        [[ $# -eq 1 ]] || {
            echo "Usage: $0 submit-all" >&2
            exit 2
        }

        mkdir -p "$LOGS"

        for species in ecoli bsub; do
            for length in 51 101 201; do
                for seed in 1 2 3; do
                    submit_one "$species" "$length" "$seed"
                done
            done
        done

        echo
        echo "Submitted tasks: $submitted"
        echo "Skipped tasks: $skipped"
        ;;

    submit-one)
        [[ $# -eq 4 ]] || {
            echo "Usage: $0 submit-one SPECIES LENGTH SEED" >&2
            exit 2
        }

        mkdir -p "$LOGS"
        submit_one "$2" "$3" "$4"
        ;;

    ecoli|bsub)
        [[ $# -eq 3 ]] || {
            echo "ERROR: worker requires species, length, seed" >&2
            exit 2
        }

        validate_args "$1" "$2" "$3"

        [[ -n "${SLURM_JOB_ID:-}" ]] || {
            echo "ERROR: run via submit-one or submit-all" >&2
            exit 2
        }

        exec "$PYTHON_BIN" -B "$PYTHON" \
            --species "$1" \
            --length "$2" \
            --seed "$3"
        ;;

    *)
        echo "Usage:"
        echo "  bash $SCRIPT submit-one ecoli 51 1"
        echo "  bash $SCRIPT submit-all"
        exit 2
        ;;
esac
