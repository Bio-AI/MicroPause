#!/usr/bin/env bash
#SBATCH --job-name=pause_interpretation
#SBATCH --partition=bio
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=/home/szhao/log/codex_jobs/pause_interpretation_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/pause_interpretation_%j.err

set -euo pipefail

ROOT="${PAUSING_PROJECT_ROOT:-/data/szhao_data/03_xijun}"
WORKFLOW="$ROOT/03_workflow/05_interpretation"
RESULTS="$ROOT/05_results"
STEP="${STEP:-preflight}"
N_CHUNKS="${N_CHUNKS:-16}"

export PAUSING_PROJECT_ROOT="$ROOT"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

case "$(readlink -f "$ROOT")" in
  /data/szhao_data/*) ;;
  *) echo "ERROR: project root is outside /data/szhao_data: $ROOT" >&2; exit 2 ;;
esac

if [[ ! -d "$WORKFLOW" ]]; then
  echo "ERROR: missing interpretation workflow: $WORKFLOW" >&2
  exit 2
fi

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh

activate_env() {
  local name="$1"
  # Some conda activate hooks inspect optional variables such as
  # MKL_INTERFACE_LAYER.  Temporarily disable nounset only for activation.
  set +u
  conda activate "$name"
  set -u
  echo -e "environment\t$name"
  echo -e "python\t$(command -v python)"
}

refuse_existing() {
  local path="$1"
  if [[ -e "$path" || -L "$path" ]]; then
    echo "ERROR: formal output already exists; this entry never overwrites results: $path" >&2
    exit 3
  fi
}

echo -e "step\t$STEP"
echo -e "project_root\t$ROOT"
echo -e "slurm_job_id\t${SLURM_JOB_ID:-not_set}"

case "$STEP" in
  preflight)
    activate_env ai
    python "$WORKFLOW/validate_interpretation_workflow.py" \
      --project-root "$ROOT" \
      --steps "$WORKFLOW/interpretation_steps.tsv" \
      --output "$ROOT/07_audit/interpretation_workflow_preflight.tsv"
    activate_env tfmodisco
    python "$WORKFLOW/motif_database/validate_motif_reproducibility.py" \
      --output "$ROOT/07_audit/motif_reproducibility_preflight.tsv"
    ;;

  group_permutation_ecoli)
    activate_env ai
    refuse_existing "$RESULTS/02_models/ecoli/rf/permutation_importance_group_seed42"
    python "$WORKFLOW/feature_importance/ecoli_group_permutation.py"
    ;;
  group_permutation_bsubtilis)
    activate_env ai
    final="$RESULTS/02_models/bsubtilis/rf/permutation_importance_group_seed42_v1"
    work="$RESULTS/02_models/bsubtilis/rf/permutation_importance_group_seed42_v1.work_${SLURM_JOB_ID}"
    refuse_existing "$final"; refuse_existing "$work"
    python "$WORKFLOW/feature_importance/bsubtilis_group_permutation.py" --workdir "$work" --final-outdir "$final"
    ;;
  group_ablation_ecoli)
    activate_env ai
    refuse_existing "$RESULTS/02_models/ecoli/rf/group_leave_one_out_ablation_seed42_v1"
    python "$WORKFLOW/feature_importance/ecoli_group_ablation.py"
    ;;
  group_ablation_bsubtilis)
    activate_env ai
    final="$RESULTS/02_models/bsubtilis/rf/group_leave_one_out_ablation_seed42_v1"
    work="$RESULTS/02_models/bsubtilis/rf/group_leave_one_out_ablation_seed42_v1.work_${SLURM_JOB_ID}"
    refuse_existing "$final"; refuse_existing "$work"
    python "$WORKFLOW/feature_importance/bsubtilis_group_ablation.py" --output-dir "$final" --work-dir "$work" --n-jobs "${SLURM_CPUS_PER_TASK:-8}"
    ;;

  individual_screen_ecoli|individual_screen_bsubtilis)
    activate_env ai
    [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]] || { echo "ERROR: this step requires sbatch --array=0-15" >&2; exit 2; }
    species="${STEP#individual_screen_}"
    out="$RESULTS/02_models/$species/rf/individual_permutation_valscreen_testconfirm_v1/validation_screen_chunks/chunk_$(printf '%02d' "$SLURM_ARRAY_TASK_ID").tsv"
    refuse_existing "$out"
    python "$WORKFLOW/feature_importance/${species}_individual_permutation.py" screen --chunk-id "$SLURM_ARRAY_TASK_ID" --n-chunks "$N_CHUNKS"
    ;;
  individual_confirm_ecoli|individual_confirm_bsubtilis)
    activate_env ai
    species="${STEP#individual_confirm_}"
    refuse_existing "$RESULTS/02_models/$species/rf/individual_permutation_valscreen_testconfirm_v1/completion.ok"
    python "$WORKFLOW/feature_importance/${species}_individual_permutation.py" confirm --n-chunks "$N_CHUNKS"
    ;;

  shape_kmer_ecoli|shape_kmer_bsubtilis)
    activate_env ai
    species="${STEP#shape_kmer_}"
    refuse_existing "$RESULTS/05_supplementary/$species/validity_controls/shape_kmer_information_overlap"
    python "$WORKFLOW/shape_kmer/${species}_shape_kmer_overlap.py"
    ;;

  deepshap_ecoli)
    activate_env ai
    refuse_existing "$RESULTS/02_models/ecoli/cnn/seed42/deepshap_formal_val_test_v1"
    python "$WORKFLOW/cnn_patterns/ecoli_deepshap.py"
    ;;
  deepshap_bsubtilis)
    activate_env ai
    final="$RESULTS/02_models/bsubtilis/cnn/seed42/deepshap_formal_val_test_v1"
    work="$RESULTS/02_models/bsubtilis/cnn/seed42/deepshap_formal_val_test_v1.work"
    refuse_existing "$final"; refuse_existing "$work"
    python "$WORKFLOW/cnn_patterns/bsubtilis_deepshap.py" --workdir "$work" --final-outdir "$final"
    ;;

  prepare_tfmodisco_ecoli)
    activate_env tfmodisco
    refuse_existing "$RESULTS/02_models/ecoli/cnn/seed42/deepshap_formal_val_test_v1/tfmodisco_inputs_hypothetical_v1"
    python "$WORKFLOW/cnn_patterns/ecoli_prepare_tfmodisco.py"
    ;;
  prepare_tfmodisco_bsubtilis)
    activate_env tfmodisco
    base="$RESULTS/02_models/bsubtilis/cnn/seed42/deepshap_formal_val_test_v1"
    final="$base/tfmodisco_inputs_hypothetical_v1"
    work="$base/tfmodisco_inputs_hypothetical_v1.work"
    refuse_existing "$final"; refuse_existing "$work"
    python "$WORKFLOW/cnn_patterns/bsubtilis_prepare_tfmodisco.py" --workdir "$work" --final-outdir "$final"
    ;;
  tfmodisco_validation_ecoli)
    activate_env tfmodisco
    refuse_existing "$RESULTS/02_models/ecoli/cnn/seed42/tfmodisco_validation_discovery_v2"
    python "$WORKFLOW/cnn_patterns/ecoli_tfmodisco_validation.py"
    ;;
  tfmodisco_validation_bsubtilis)
    activate_env tfmodisco
    base="$RESULTS/02_models/bsubtilis/cnn/seed42"
    input="$base/deepshap_formal_val_test_v1/tfmodisco_inputs_hypothetical_v1"
    final="$base/tfmodisco_validation_discovery_v1"
    work="$base/tfmodisco_validation_discovery_v1.work_${SLURM_JOB_ID}"
    refuse_existing "$final"; refuse_existing "$work"
    python "$WORKFLOW/cnn_patterns/bsubtilis_tfmodisco_validation.py" --input-dir "$input" --workdir "$work" --final-outdir "$final" --slurm-job-id "$SLURM_JOB_ID"
    ;;
  tfmodisco_test_bsubtilis)
    activate_env tfmodisco
    base="$RESULTS/02_models/bsubtilis/cnn/seed42"
    input="$base/deepshap_formal_val_test_v1/tfmodisco_inputs_hypothetical_v1"
    validation="$base/tfmodisco_validation_discovery_v1"
    final="$base/tfmodisco_test_confirmation_v1"
    work="$base/tfmodisco_test_confirmation_v1.work_${SLURM_JOB_ID}"
    refuse_existing "$final"; refuse_existing "$work"
    python "$WORKFLOW/cnn_patterns/bsubtilis_tfmodisco_test.py" --input-dir "$input" --validation-dir "$validation" --workdir "$work" --final-outdir "$final" --slurm-job-id "$SLURM_JOB_ID"
    ;;
  tfmodisco_test_ecoli)
    activate_env tfmodisco
    base="$RESULTS/02_models/ecoli/cnn/seed42"
    input="$base/deepshap_formal_val_test_v1/tfmodisco_inputs_hypothetical_v1"
    validation="$base/tfmodisco_validation_discovery_v2"
    final="$base/tfmodisco_test_confirmation_v1"
    work="$base/tfmodisco_test_confirmation_v1.work_${SLURM_JOB_ID}"
    refuse_existing "$final"; refuse_existing "$work"
    python "$WORKFLOW/cnn_patterns/ecoli_tfmodisco_test.py" --input-dir "$input" --validation-dir "$validation" --workdir "$work" --final-outdir "$final" --slurm-job-id "$SLURM_JOB_ID"
    ;;
  compare_tfmodisco_ecoli)
    activate_env tfmodisco
    refuse_existing "$RESULTS/02_models/ecoli/cnn/seed42/tfmodisco_validation_test_comparison_v1"
    python "$WORKFLOW/cnn_patterns/ecoli_compare_tfmodisco.py"
    ;;
  compare_tfmodisco_bsubtilis)
    activate_env tfmodisco
    base="$RESULTS/02_models/bsubtilis/cnn/seed42"
    validation="$base/tfmodisco_validation_discovery_v1"
    test="$base/tfmodisco_test_confirmation_v1"
    final="$base/tfmodisco_validation_test_comparison_v1"
    work="$base/tfmodisco_validation_test_comparison_v1.work_${SLURM_JOB_ID}"
    refuse_existing "$final"; refuse_existing "$work"
    python "$WORKFLOW/cnn_patterns/bsubtilis_compare_tfmodisco.py" --validation-dir "$validation" --test-dir "$test" --workdir "$work" --final-outdir "$final" --slurm-job-id "$SLURM_JOB_ID"
    ;;

  hcr_motif_enrichment)
    activate_env ai
    refuse_existing "$RESULTS/03_interpretation/hcr_motif_enrichment/hcr_motif_enrichment_validation_test_v1"
    python "$WORKFLOW/motif_database/hcr_motif_enrichment.py" --slurm-job-id "$SLURM_JOB_ID"
    ;;

  tomtom_ecoli|tomtom_bsubtilis)
    activate_env tfmodisco
    species="${STEP#tomtom_}"
    base="$RESULTS/02_models/$species/cnn/seed42"
    if [[ "$species" == "ecoli" ]]; then
      final="$base/tomtom_regulondb_v3"
    else
      final="$base/tomtom_known_tf_motifs_v1"
    fi
    work="$final.work_${SLURM_JOB_ID}"
    refuse_existing "$final"; refuse_existing "$work"
    python "$WORKFLOW/motif_database/run_tomtom.py" --species "$species" --workdir "$work" --final-outdir "$final" --slurm-job-id "$SLURM_JOB_ID"
    ;;

  transcript_regions_build)
    activate_env ai
    refuse_existing "$RESULTS/03_interpretation/transcript_regions/primary_gfffill_mask_construction_complete.txt"
    python "$WORKFLOW/transcript_regions/build_transcript_regions.py"
    ;;
  transcript_regions_statistics)
    activate_env ai
    refuse_existing "$RESULTS/03_interpretation/transcript_regions/primary_gfffill_mask_occurrence_statistics_v1"
    python "$WORKFLOW/transcript_regions/transcript_region_statistics.py"
    ;;

  *)
    echo "ERROR: unknown STEP: $STEP" >&2
    echo "See $WORKFLOW/interpretation_steps.tsv for valid step names." >&2
    exit 2
    ;;
esac

echo -e "status\tPASS"
