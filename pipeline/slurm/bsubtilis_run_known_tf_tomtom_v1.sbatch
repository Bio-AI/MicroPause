#!/bin/bash
#SBATCH --job-name=bsub_tomtom_known
#SBATCH --time=02:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_tomtom_known_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_tomtom_known_%j.err

set -euo pipefail

BROOT=/data/szhao_data/03_Bacterial/species/bsubtilis
MODEL_ROOT=${BROOT}/results/model_cnn/seqonly201_strict500_seed42_v1
SCRIPT_ROOT=${BROOT}/scripts
MEME_ENV=/data/szhao_data/software/miniconda3/envs/meme
PY=${MEME_ENV}/bin/python
TOMTOM=${MEME_ENV}/bin/tomtom
VALIDATION_H5=${MODEL_ROOT}/tfmodisco_validation_discovery_v1/validation_discovery_modisco_results.h5
TEST_H5=${MODEL_ROOT}/tfmodisco_test_confirmation_v1/test_confirmation_modisco_results.h5
COMPARISON=${MODEL_ROOT}/tfmodisco_validation_test_comparison_v1/validation_motif_test_confirmation_summary.tsv
GENOME=${BROOT}/ref/bsubtilis_168_NC_000964.3.fna
DB_FINAL=${BROOT}/resources/motif_databases/known_tf_motifs_20260802_v1
DB_WORK=${DB_FINAL}.work
OUT_FINAL=${MODEL_ROOT}/tomtom_known_tf_motifs_v1
OUT_WORK=${OUT_FINAL}.work

echo "START_TIME=$(date -Iseconds)"
echo "HOST=$(hostname)"
echo "JOB_ID=${SLURM_JOB_ID:-NA}"
echo "DB_FINAL=${DB_FINAL}"
echo "OUT_FINAL=${OUT_FINAL}"

for path in "${BROOT}" "${MODEL_ROOT}" "${SCRIPT_ROOT}"; do
    resolved=$(readlink -f "${path}")
    case "${resolved}" in
        /data/szhao_data/03_Bacterial/species/bsubtilis/*|/data/szhao_data/03_Bacterial/species/bsubtilis) ;;
        *) echo "ERROR: path outside B. subtilis root: ${resolved}" >&2; exit 20 ;;
    esac
done

for required in \
    "${VALIDATION_H5}" "${TEST_H5}" "${COMPARISON}" "${GENOME}" \
    "${SCRIPT_ROOT}/bsubtilis_prepare_known_tf_tomtom_v1.py" \
    "${SCRIPT_ROOT}/bsubtilis_summarize_known_tf_tomtom_v1.py" \
    "${PY}" "${TOMTOM}"
do
    if [[ ! -e "${required}" ]]; then
        echo "ERROR: missing input: ${required}" >&2
        exit 21
    fi
done
for target in "${DB_FINAL}" "${DB_WORK}" "${OUT_FINAL}" "${OUT_WORK}"; do
    if [[ -e "${target}" || -L "${target}" ]]; then
        echo "ERROR: versioned target already exists: ${target}" >&2
        exit 22
    fi
done

echo "b00b45d6388eb845d1bff908ac0e44e9e2be7a8bdbfd09d2b3cd7c08df9f432d  ${VALIDATION_H5}" | sha256sum -c -
echo "c6c5db920c09d7bbb27e5a2dd0563c9c9a6bda2c76923bfdb3801c899bb041cd  ${TEST_H5}" | sha256sum -c -
"${TOMTOM}" -version
"${PY}" -c 'import h5py,numpy,pandas,requests; print("ANALYSIS_IMPORTS_OK")'

"${PY}" "${SCRIPT_ROOT}/bsubtilis_prepare_known_tf_tomtom_v1.py" \
    --validation-h5 "${VALIDATION_H5}" \
    --test-h5 "${TEST_H5}" \
    --genome-fasta "${GENOME}" \
    --db-work-root "${DB_WORK}" \
    --out-work-root "${OUT_WORK}"

COLLECTF_DB=${DB_WORK}/collectf_bsub168_min3.meme
REGPRECISE_DB=${DB_WORK}/regprecise_bsub168_min3.meme
VALIDATION_QUERY=${OUT_WORK}/validation_tfmodisco_core_motifs.meme
TEST_QUERY=${OUT_WORK}/test_tfmodisco_core_motifs.meme

for spec in \
    "validation_collectf|${VALIDATION_QUERY}|${COLLECTF_DB}" \
    "test_collectf|${TEST_QUERY}|${COLLECTF_DB}" \
    "validation_regprecise|${VALIDATION_QUERY}|${REGPRECISE_DB}" \
    "test_regprecise|${TEST_QUERY}|${REGPRECISE_DB}"
do
    IFS='|' read -r run query database <<< "${spec}"
    "${TOMTOM}" \
        -oc "${OUT_WORK}/${run}" \
        -dist pearson \
        -min-overlap 5 \
        -thresh 1 \
        "${query}" "${database}"
done

/data/szhao_data/software/miniconda3/bin/conda list -p "${MEME_ENV}" --explicit \
    > "${OUT_WORK}/meme_environment_explicit.txt"
/data/szhao_data/software/miniconda3/bin/conda env export -p "${MEME_ENV}" \
    > "${OUT_WORK}/meme_environment.yml"

"${PY}" "${SCRIPT_ROOT}/bsubtilis_summarize_known_tf_tomtom_v1.py" \
    --out-root "${OUT_WORK}" \
    --db-root "${DB_WORK}" \
    --comparison-tsv "${COMPARISON}"

mv "${DB_WORK}" "${DB_FINAL}"
mv "${OUT_WORK}" "${OUT_FINAL}"
echo "END_TIME=$(date -Iseconds)"
echo "TOMTOM_KNOWN_TF_DONE"
