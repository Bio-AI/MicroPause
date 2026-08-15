#!/bin/bash
# Submit as: sbatch run_pause_site_pipeline.sbatch ecoli /data/szhao_data/03_xijun/05_results/pause_sites_rebuilt/ecoli
#             sbatch run_pause_site_pipeline.sbatch bsubtilis /data/szhao_data/03_xijun/05_results/pause_sites_rebuilt/bsubtilis
# This launcher intentionally refuses both existing final outputs and stale work directories.
#SBATCH --job-name=pause_sites
#SBATCH --partition=bio
#SBATCH --time=04:00:00
#SBATCH --mem=12G
#SBATCH --cpus-per-task=2
#SBATCH --output=/home/szhao/log/codex_jobs/pause_sites_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/pause_sites_%j.err

set -euo pipefail

if [[ $# -ne 2 || ( "$1" != "ecoli" && "$1" != "bsubtilis" ) ]]; then
    echo "Usage: sbatch $0 {ecoli|bsubtilis} /absolute/new/output/species_directory" >&2
    exit 2
fi
SPECIES="$1"
SPECIES_ROOT="$2"

source /data/szhao_data/03_xijun/03_workflow/config/project_paths.sh
source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan

for command in python samtools paraclu bedtools; do
    command -v "${command}" >/dev/null 2>&1 || { echo "ERROR: ${command} is unavailable" >&2; exit 1; }
done

SCRIPT_DIR="${WORKFLOW_ROOT}/01_pause_sites"
SAMPLE_SHEET="${SCRIPT_DIR}/pause_site_samples.tsv"
WORK_ROOT="${SPECIES_ROOT}.work_${SLURM_JOB_ID}"

case "${SPECIES_ROOT}" in
    "${RESULTS_ROOT}"/*) ;;
    *) echo "ERROR: result path escaped project tree: ${SPECIES_ROOT}" >&2; exit 1 ;;
esac
[[ -s "${SAMPLE_SHEET}" && ! -L "${SAMPLE_SHEET}" ]] || { echo "ERROR: invalid sample sheet" >&2; exit 1; }
[[ ! -e "${SPECIES_ROOT}" ]] || { echo "ERROR: refusing to overwrite ${SPECIES_ROOT}" >&2; exit 1; }
[[ ! -e "${WORK_ROOT}" ]] || { echo "ERROR: stale work directory ${WORK_ROOT}" >&2; exit 1; }

N_SAMPLES=$(awk -F '\t' -v species="${SPECIES}" 'NR>1 && $1==species {n++} END {print n+0}' "${SAMPLE_SHEET}")
[[ "${N_SAMPLES}" -ge 2 ]] || { echo "ERROR: fewer than two formal samples for ${SPECIES}" >&2; exit 1; }
mkdir -p "${WORK_ROOT}"

echo "Start: $(date --iso-8601=seconds)"
echo "Species: ${SPECIES}; formal samples: ${N_SAMPLES}"
echo "Environment: $(python --version)"

while IFS=$'\t' read -r species sample bam fai contig; do
    [[ "${species}" == "${SPECIES}" ]] || continue
    [[ -s "${bam}" && -s "${bam}.bai" && -s "${fai}" ]] || { echo "ERROR: missing BAM, BAI, or FAI for ${sample}" >&2; exit 1; }
    python "${SCRIPT_DIR}/call_sample_pause_sites.py" \
        --sample "${sample}" --bam "${bam}" --fai "${fai}" \
        --outdir "${WORK_ROOT}/per_sample/${sample}"
done < "${SAMPLE_SHEET}"

python "${SCRIPT_DIR}/build_consensus_events.py" \
    --species "${SPECIES}" --sample-sheet "${SAMPLE_SHEET}" \
    --per-sample-root "${WORK_ROOT}/per_sample" \
    --outdir "${WORK_ROOT}/consensus_events"

FAI=$(awk -F '\t' -v species="${SPECIES}" 'NR>1 && $1==species {print $4; exit}' "${SAMPLE_SHEET}")
python "${SCRIPT_DIR}/select_shared_summits.py" \
    --species "${SPECIES}" --sample-sheet "${SAMPLE_SHEET}" \
    --per-sample-root "${WORK_ROOT}/per_sample" \
    --events "${WORK_ROOT}/consensus_events/${SPECIES}.support_ge2.events.merged.bed" \
    --fai "${FAI}" --outdir "${WORK_ROOT}/shared_summits"

grep -q $'^status\tPASS$' "${WORK_ROOT}/consensus_events/summary/consensus_events_qc.tsv"
grep -q $'^status\tPASS$' "${WORK_ROOT}/shared_summits/summary/shared_summit_qc.tsv"
mv "${WORK_ROOT}" "${SPECIES_ROOT}"

echo "Output: ${SPECIES_ROOT}"
echo "Finish: $(date --iso-8601=seconds)"
