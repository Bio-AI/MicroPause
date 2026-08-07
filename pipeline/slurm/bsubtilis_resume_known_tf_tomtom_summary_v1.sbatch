#!/bin/bash
#SBATCH --job-name=bsub_tomtom_sum
#SBATCH --time=00:15:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_tomtom_sum_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_tomtom_sum_%j.err

set -euo pipefail

BROOT=/data/szhao_data/03_Bacterial/species/bsubtilis
MODEL_ROOT=${BROOT}/results/model_cnn/seqonly201_strict500_seed42_v1
SCRIPT_ROOT=${BROOT}/scripts
MEME_ENV=/data/szhao_data/software/miniconda3/envs/meme
PY=${MEME_ENV}/bin/python
DB_FINAL=${BROOT}/resources/motif_databases/known_tf_motifs_20260802_v1
DB_WORK=${DB_FINAL}.work
OUT_FINAL=${MODEL_ROOT}/tomtom_known_tf_motifs_v1
OUT_WORK=${OUT_FINAL}.work
COMPARISON=${MODEL_ROOT}/tfmodisco_validation_test_comparison_v1/validation_motif_test_confirmation_summary.tsv

echo "START_TIME=$(date -Iseconds)"
echo "HOST=$(hostname)"
echo "JOB_ID=${SLURM_JOB_ID:-NA}"
echo "MODE=summary_only_reuse_job_286023_tomtom_outputs"
echo "DB_WORK=${DB_WORK}"
echo "DB_FINAL=${DB_FINAL}"
echo "OUT_WORK=${OUT_WORK}"
echo "OUT_FINAL=${OUT_FINAL}"

for required in \
    "${DB_WORK}/known_tf_motif_manifest.tsv" \
    "${DB_WORK}/resource_manifest.json" \
    "${OUT_WORK}/validation_collectf/tomtom.tsv" \
    "${OUT_WORK}/test_collectf/tomtom.tsv" \
    "${OUT_WORK}/validation_regprecise/tomtom.tsv" \
    "${OUT_WORK}/test_regprecise/tomtom.tsv" \
    "${OUT_WORK}/validation_query_manifest.tsv" \
    "${OUT_WORK}/test_query_manifest.tsv" \
    "${COMPARISON}" \
    "${SCRIPT_ROOT}/bsubtilis_summarize_known_tf_tomtom_v1.py"
do
    if [[ ! -s "${required}" ]]; then
        echo "ERROR: required resume input missing or empty: ${required}" >&2
        exit 30
    fi
done
for final in "${DB_FINAL}" "${OUT_FINAL}"; do
    if [[ -e "${final}" || -L "${final}" ]]; then
        echo "ERROR: final target already exists: ${final}" >&2
        exit 31
    fi
done
for work in "${DB_WORK}" "${OUT_WORK}"; do
    resolved=$(readlink -f "${work}")
    case "${resolved}" in
        /data/szhao_data/03_Bacterial/species/bsubtilis/*) ;;
        *) echo "ERROR: work path outside B. subtilis root: ${resolved}" >&2; exit 32 ;;
    esac
    if [[ -L "${work}" ]]; then
        echo "ERROR: work path is symlink: ${work}" >&2
        exit 33
    fi
done

echo "1795f283cbf371866a6fa3b668a029d426a8e6a7d977a4e76750bc62ded498d1  ${OUT_WORK}/validation_collectf/tomtom.tsv" | sha256sum -c -
echo "e280b163457ef64024ad8bcb0fa9a3a12ffba96993cd49a11c05898027cf88ca  ${OUT_WORK}/test_collectf/tomtom.tsv" | sha256sum -c -
echo "bba07558e8d7b7bfac57e83503e349dde5f361dd2c5633cdec27d34d07160930  ${OUT_WORK}/validation_regprecise/tomtom.tsv" | sha256sum -c -
echo "c8b940c20261e64bdb827cc41b92a193e7c85e38bb51a07dc0d113a86523164d  ${OUT_WORK}/test_regprecise/tomtom.tsv" | sha256sum -c -

"${PY}" "${SCRIPT_ROOT}/bsubtilis_summarize_known_tf_tomtom_v1.py" \
    --out-root "${OUT_WORK}" \
    --db-root "${DB_WORK}" \
    --comparison-tsv "${COMPARISON}"

if [[ "$(cat "${OUT_WORK}/TOMTOM_COMPLETE")" != "PASS" ]]; then
    echo "ERROR: completion marker missing or invalid" >&2
    exit 34
fi

mv "${DB_WORK}" "${DB_FINAL}"
mv "${OUT_WORK}" "${OUT_FINAL}"
echo "END_TIME=$(date -Iseconds)"
echo "TOMTOM_SUMMARY_RESUME_DONE"
