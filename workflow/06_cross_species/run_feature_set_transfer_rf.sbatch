#!/usr/bin/env bash
# Twelve primary feature sets, evaluated in both transfer directions.

#SBATCH --job-name=pause_features
#SBATCH --partition=bio
#SBATCH --array=0-23%4
#SBATCH --time=04:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=8
#SBATCH --output=/home/szhao/log/codex_jobs/pause_features_%A_%a.out
#SBATCH --error=/home/szhao/log/codex_jobs/pause_features_%A_%a.err

# Conda activation scripts may reference initially unset MKL variables.
# Activate the environment before enabling nounset mode.
set -eo pipefail

source /data/szhao_data/03_xijun/03_workflow/config/project_paths.sh
SCRIPT_ROOT="${WORKFLOW_ROOT}/04_cross_species"
SCRIPT="${SCRIPT_ROOT}/feature_set_transfer.py"
RESULT_ROOT="${CROSS_SPECIES_RESULTS_ROOT}/rf_feature_sets_target_test"
TASK_INDEX="${SLURM_ARRAY_TASK_ID:?SLURM array task index is required}"

variants=(full shape_only positional_only kmer3_only kmer4_only kmer5_only gc_composition_only stacking_energy_only rna_dna_hybrid_only rna_hairpin_mfe_only g4_only no_shape)
sources=(ecoli bsubtilis)
[[ "${TASK_INDEX}" =~ ^[0-9]+$ && "${TASK_INDEX}" -ge 0 && "${TASK_INDEX}" -lt 24 ]] || { echo "ERROR: task index must be 0..23" >&2; exit 1; }
source_index=$(( TASK_INDEX / ${#variants[@]} ))
variant_index=$(( TASK_INDEX % ${#variants[@]} ))
source_species="${sources[${source_index}]}"
variant="${variants[${variant_index}]}"
if [[ "${source_species}" == "ecoli" ]]; then target_species="bsubtilis"; else target_species="ecoli"; fi
final_dir="${RESULT_ROOT}/${source_species}_to_${target_species}/${variant}"

case "${RESULT_ROOT}" in "${CROSS_SPECIES_RESULTS_ROOT}"/*) ;; *) echo "ERROR: unsafe result root" >&2; exit 1 ;; esac
[[ -s "${SCRIPT}" && ! -L "${SCRIPT}" ]] || { echo "ERROR: invalid script ${SCRIPT}" >&2; exit 1; }
[[ ! -e "${final_dir}" ]] || { echo "ERROR: refusing to overwrite ${final_dir}" >&2; exit 1; }

mkdir -p /home/szhao/log/codex_jobs "${RESULT_ROOT}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ai
set -u

echo "Start: $(date --iso-8601=seconds)"
echo "Task: ${TASK_INDEX}; ${source_species} -> ${target_species}; ${variant}"
python --version
python -c 'import joblib, numpy, pandas, sklearn; print("numpy", numpy.__version__); print("pandas", pandas.__version__); print("sklearn", sklearn.__version__)'
python "${SCRIPT}" --project-root "${PROJECT_ROOT}" --result-root "${RESULT_ROOT}" --task-index "${TASK_INDEX}"
[[ "$(cat "${final_dir}/TASK_COMPLETE")" == "PASS" ]] || { echo "ERROR: completion marker missing" >&2; exit 1; }
sha256sum "${SCRIPT}" "${SCRIPT_ROOT}/run_feature_set_transfer_rf.sbatch" "${WORKFLOW_ROOT}/config/project_paths.sh" > "${final_dir}/source_code.sha256"
echo "Output: ${final_dir}"
echo "Finish: $(date --iso-8601=seconds)"
