#!/bin/bash
# Submit as: sbatch run_model_input_pipeline.sbatch ecoli /absolute/pause_site_output /absolute/new/model_input_output
#             sbatch run_model_input_pipeline.sbatch bsubtilis /absolute/pause_site_output /absolute/new/model_input_output
# The final output directory must be new. Frozen migrated data are never overwritten.
#SBATCH --job-name=model_input
#SBATCH --partition=bio
#SBATCH --time=06:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#SBATCH --output=/home/szhao/log/codex_jobs/model_input_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/model_input_%j.err

set -euo pipefail
[[ $# -eq 3 ]] || { echo "Usage: sbatch $0 {ecoli|bsubtilis} PAUSE_SITE_ROOT NEW_OUTPUT_ROOT" >&2; exit 2; }
SPECIES="$1"; PAUSE_ROOT="$2"; OUT_ROOT="$3"
[[ "${SPECIES}" == "ecoli" || "${SPECIES}" == "bsubtilis" ]] || { echo "Invalid species" >&2; exit 2; }

source /data/szhao_data/03_xijun/03_workflow/config/project_paths.sh
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan
SCRIPT_DIR="${WORKFLOW_ROOT}/02_model_input"
CONFIG="${SCRIPT_DIR}/model_input_species.tsv"
case "${PAUSE_ROOT}" in "${RESULTS_ROOT}"/*) ;; *) echo "Pause-site input escapes project results tree" >&2; exit 1;; esac
case "${OUT_ROOT}" in "${RESULTS_ROOT}"/*) ;; *) echo "Output escapes project results tree" >&2; exit 1;; esac
[[ ! -e "${OUT_ROOT}" ]] || { echo "Refusing to overwrite ${OUT_ROOT}" >&2; exit 1; }
WORK_ROOT="${OUT_ROOT}.work_${SLURM_JOB_ID}"
[[ ! -e "${WORK_ROOT}" ]] || { echo "Stale work directory exists: ${WORK_ROOT}" >&2; exit 1; }
read -r CONTIG CONTIG_LENGTH FASTA GFF EXPECTED_POSITIVES EXPECTED_STRICT_ROWS SAMPLES < <(awk -F '\t' -v species="${SPECIES}" 'NR>1 && $1==species {print $2,$3,$4,$5,$6,$7,$8; exit}' "${CONFIG}")
[[ -n "${CONTIG}" ]] || { echo "Species not in configuration" >&2; exit 1; }
for input in "${FASTA}" "${GFF}" "${PAUSE_ROOT}/shared_summits/shared_summit_metadata.tsv" "${PAUSE_ROOT}/consensus_events/${SPECIES}.support_ge2.events.merged.bed"; do
    [[ -s "${input}" && ! -L "${input}" ]] || { echo "Missing or invalid input: ${input}" >&2; exit 1; }
done
mkdir -p "${WORK_ROOT}"

python "${SCRIPT_DIR}/make_positive_windows.py" --species "${SPECIES}" --contig "${CONTIG}" --fasta "${FASTA}" --shared-summits "${PAUSE_ROOT}/shared_summits/shared_summit_metadata.tsv" --outdir "${WORK_ROOT}/positive_windows"
python "${SCRIPT_DIR}/build_matched_windows.py" --species "${SPECIES}" --samples "${SAMPLES}" --contig "${CONTIG}" --fasta "${FASTA}" --gff "${GFF}" --per-sample-root "${PAUSE_ROOT}/per_sample" --events "${PAUSE_ROOT}/consensus_events/${SPECIES}.support_ge2.events.merged.bed" --positive-input "${WORK_ROOT}/positive_windows/${SPECIES}_shared_summit_positive201.tsv" --outdir "${WORK_ROOT}/matched_windows"
python "${SCRIPT_DIR}/freeze_block_split.py" --species "${SPECIES}" --input "${WORK_ROOT}/matched_windows/${SPECIES}_shared_summit_posneg201_matched.tsv" --contig "${CONTIG}" --contig-length "${CONTIG_LENGTH}" --expected-positives "${EXPECTED_POSITIVES}" --expected-strict-rows "${EXPECTED_STRICT_ROWS}" --out-root "${WORK_ROOT}/splits"

grep -q $'^status\tPASS$' "${WORK_ROOT}/positive_windows/positive_windows_qc.tsv"
grep -q $'^status\tPASS$' "${WORK_ROOT}/matched_windows/summary/matched_negative_summary.tsv"
grep -q '"status": "PASS"' "${WORK_ROOT}/splits/block50kb_seed42_strict500_frozen/freeze_manifest.json"
mv "${WORK_ROOT}" "${OUT_ROOT}"
echo "status=PASS"
echo "output=${OUT_ROOT}"
