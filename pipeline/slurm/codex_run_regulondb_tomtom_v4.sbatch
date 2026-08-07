#!/bin/bash
#SBATCH --job-name=tomtom_rdb_v4
#SBATCH --time=02:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --output=/home/szhao/log/codex_jobs/tomtom_rdb_v4_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/tomtom_rdb_v4_%j.err

set -euo pipefail

CONDA_ROOT=/data/szhao_data/software/miniconda3
MEME_ENV=/data/szhao_data/software/miniconda3/envs/meme
RUN_PY=${MEME_ENV}/bin/python
SCRIPT_ROOT=/data/szhao_data/03_Bacterial/scripts
MODEL_ROOT=/data/szhao_data/03_Bacterial/results/model_cnn/seqonly201_strict500_seed42_v1
VALIDATION_H5=${MODEL_ROOT}/tfmodisco_validation_discovery_v2/validation_discovery_modisco_results.h5
TEST_H5=${MODEL_ROOT}/tfmodisco_test_confirmation_v1/test_confirmation_modisco_results.h5
COMPARISON_TSV=${MODEL_ROOT}/tfmodisco_validation_test_comparison_v1/validation_motif_test_confirmation_summary.tsv
GENOME=/data/szhao_data/03_Bacterial/ref/ecoli_MG1655_NC_000913.3.fna
CA_ROOT=/data/szhao_data/03_Bacterial/resources/motif_databases/regulondb_tls_ca_v1
DB_ROOT=/data/szhao_data/03_Bacterial/resources/motif_databases/regulondb_v12_pssm_v5_v3
OUT_ROOT=${MODEL_ROOT}/tomtom_regulondb_v3

echo "START_TIME=$(date -Iseconds)"
echo "HOST=$(hostname)"
echo "JOB_ID=${SLURM_JOB_ID:-NA}"
echo "MEME_ENV=${MEME_ENV}"
echo "CA_ROOT=${CA_ROOT}"
echo "DB_ROOT=${DB_ROOT}"
echo "OUT_ROOT=${OUT_ROOT}"

for required in \
    "${VALIDATION_H5}" \
    "${TEST_H5}" \
    "${COMPARISON_TSV}" \
    "${GENOME}" \
    "${SCRIPT_ROOT}/codex_prepare_regulondb_tomtom_v3.py" \
    "${SCRIPT_ROOT}/codex_summarize_regulondb_tomtom_v1.py"
do
    if [[ ! -e "${required}" ]]; then
        echo "ERROR: required input missing: ${required}" >&2
        exit 10
    fi
done

if [[ -e "${DB_ROOT}" || -e "${OUT_ROOT}" ]]; then
    echo "ERROR: versioned database or output directory exists" >&2
    exit 11
fi
for required_ca in \
    "${CA_ROOT}/gsrsaovsslca2018.pem" \
    "${CA_ROOT}/certifi_plus_globalsign_rsa_ov_ssl_ca_2018.pem"
do
    if [[ ! -s "${required_ca}" ]]; then
        echo "ERROR: verified CA input missing: ${required_ca}" >&2
        exit 13
    fi
done

source "${CONDA_ROOT}/etc/profile.d/conda.sh"
if [[ ! -d "${MEME_ENV}" ]]; then
    conda create -y \
        -p "${MEME_ENV}" \
        --override-channels \
        -c conda-forge \
        -c bioconda \
        meme=5.5.9 \
        certifi \
        h5py \
        numpy \
        pandas \
        requests
fi

if ! "${RUN_PY}" -c \
    "import certifi,h5py,numpy,pandas,requests" >/dev/null 2>&1
then
    conda install -y \
        -p "${MEME_ENV}" \
        --override-channels \
        -c conda-forge \
        -c bioconda \
        meme=5.5.9 \
        certifi \
        h5py \
        numpy \
        pandas \
        requests
fi

if [[ ! -x "${MEME_ENV}/bin/tomtom" ]]; then
    echo "ERROR: tomtom is unavailable in ${MEME_ENV}" >&2
    exit 12
fi

"${MEME_ENV}/bin/tomtom" -version
"${RUN_PY}" -c \
    "import certifi,h5py,numpy,pandas,requests; print('ANALYSIS_IMPORTS_OK')"

CERTIFI_CA=$("${RUN_PY}" -c "import certifi; print(certifi.where())")
openssl verify \
    -CAfile "${CERTIFI_CA}" \
    "${CA_ROOT}/gsrsaovsslca2018.pem"

export PYTHONUTF8=1

"${RUN_PY}" \
    "${SCRIPT_ROOT}/codex_prepare_regulondb_tomtom_v3.py" \
    --validation-h5 "${VALIDATION_H5}" \
    --test-h5 "${TEST_H5}" \
    --genome-fasta "${GENOME}" \
    --ca-bundle \
    "${CA_ROOT}/certifi_plus_globalsign_rsa_ov_ssl_ca_2018.pem" \
    --db-root "${DB_ROOT}" \
    --out-root "${OUT_ROOT}"

VALIDATION_QUERY=${OUT_ROOT}/validation_tfmodisco_core_motifs.meme
TEST_QUERY=${OUT_ROOT}/test_tfmodisco_core_motifs.meme
PRIMARY_DB=${DB_ROOT}/regulondb_v12_pssm_v5_confirmed_strong_tfbs.meme
ALL_DB=${DB_ROOT}/regulondb_v12_pssm_v5_all_tfbs.meme

"${MEME_ENV}/bin/tomtom" \
    -oc "${OUT_ROOT}/validation_confirmed_strong" \
    -dist pearson \
    -min-overlap 5 \
    -thresh 1 \
    "${VALIDATION_QUERY}" "${PRIMARY_DB}"

"${MEME_ENV}/bin/tomtom" \
    -oc "${OUT_ROOT}/test_confirmed_strong" \
    -dist pearson \
    -min-overlap 5 \
    -thresh 1 \
    "${TEST_QUERY}" "${PRIMARY_DB}"

"${MEME_ENV}/bin/tomtom" \
    -oc "${OUT_ROOT}/validation_all" \
    -dist pearson \
    -min-overlap 5 \
    -thresh 1 \
    "${VALIDATION_QUERY}" "${ALL_DB}"

"${MEME_ENV}/bin/tomtom" \
    -oc "${OUT_ROOT}/test_all" \
    -dist pearson \
    -min-overlap 5 \
    -thresh 1 \
    "${TEST_QUERY}" "${ALL_DB}"

"${RUN_PY}" \
    "${SCRIPT_ROOT}/codex_summarize_regulondb_tomtom_v1.py" \
    --out-root "${OUT_ROOT}" \
    --comparison-tsv "${COMPARISON_TSV}"

"${CONDA_ROOT}/bin/conda" list -p "${MEME_ENV}" --explicit \
    > "${OUT_ROOT}/meme_environment_explicit.txt"
"${CONDA_ROOT}/bin/conda" env export -p "${MEME_ENV}" \
    > "${OUT_ROOT}/meme_environment.yml"

printf "complete\n" > "${OUT_ROOT}/TOMTOM_COMPLETE"
echo "END_TIME=$(date -Iseconds)"
