#!/bin/bash
#SBATCH --job-name=bsub_multi_v1
#SBATCH --partition=bio
#SBATCH --time=00:30:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_multi_v1_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_multi_v1_%j.err

set -euo pipefail

PROJECT=/data/szhao_data/03_Bacterial/species/bsubtilis
INPUT_DIR="${PROJECT}/results/summit10_mapq10_min30_l200_d2_v1/per_sample_bed"
OUT_DIR="${PROJECT}/results/multiinter_summit10_mapq10_min30_l200_d2_v1"
WORK_DIR="${OUT_DIR}.work_${SLURM_JOB_ID:-manual}"

SAMPLES=(SRR1232437 SRR10987372 SRR10987373 SRR10987374)

case "${OUT_DIR}" in
    "${PROJECT}"/results/*) ;;
    *) echo "ERROR: output path escaped project results tree: ${OUT_DIR}" >&2; exit 1 ;;
esac

if [[ -e "${OUT_DIR}" ]]; then
    echo "ERROR: refusing to overwrite existing output: ${OUT_DIR}" >&2
    exit 1
fi
if [[ -e "${WORK_DIR}" ]]; then
    echo "ERROR: work directory already exists: ${WORK_DIR}" >&2
    exit 1
fi

source /data/szhao_data/software/miniconda3/etc/profile.d/conda.sh
conda activate ruiyan
command -v bedtools >/dev/null 2>&1 || { echo "ERROR: bedtools not found" >&2; exit 1; }

mkdir -p "${WORK_DIR}/summary"

PLUS_BEDS=()
MINUS_BEDS=()

printf "sample\tinput_order\tplus_bed\tplus_records\tminus_bed\tminus_records\n" \
    > "${WORK_DIR}/summary/input_manifest.tsv"

echo "Start: $(date --iso-8601=seconds)"
echo "Host: $(hostname)"
echo "Bedtools: $(bedtools --version)"
echo "Scope: strand-separated multiinter and support-count QC only"

order=0
for sample in "${SAMPLES[@]}"; do
    order=$((order + 1))
    plus="${INPUT_DIR}/${sample}.summit10.mapq10.min30.l200.d2.plus.bed"
    minus="${INPUT_DIR}/${sample}.summit10.mapq10.min30.l200.d2.minus.bed"

    for input in "${plus}" "${minus}"; do
        if [[ ! -s "${input}" ]]; then
            echo "ERROR: missing or empty input: ${input}" >&2
            exit 1
        fi
        if [[ -L "${input}" ]]; then
            echo "ERROR: symlink input is not permitted: ${input}" >&2
            exit 1
        fi
    done

    awk -F '\t' 'NF != 6 || $6 != "+" || $2 < 0 || $3 <= $2 {bad++} END {exit(bad > 0)}' "${plus}" || {
        echo "ERROR: invalid plus BED: ${plus}" >&2
        exit 1
    }
    awk -F '\t' 'NF != 6 || $6 != "-" || $2 < 0 || $3 <= $2 {bad++} END {exit(bad > 0)}' "${minus}" || {
        echo "ERROR: invalid minus BED: ${minus}" >&2
        exit 1
    }

    plus_n=$(wc -l < "${plus}")
    minus_n=$(wc -l < "${minus}")
    printf "%s\t%d\t%s\t%d\t%s\t%d\n" \
        "${sample}" "${order}" "${plus}" "${plus_n}" "${minus}" "${minus_n}" \
        >> "${WORK_DIR}/summary/input_manifest.tsv"

    PLUS_BEDS+=("${plus}")
    MINUS_BEDS+=("${minus}")
done

PLUS_OUT="${WORK_DIR}/bsubtilis_plus.summit10.mapq10.min30.l200.d2.multiinter.tsv"
MINUS_OUT="${WORK_DIR}/bsubtilis_minus.summit10.mapq10.min30.l200.d2.multiinter.tsv"

bedtools multiinter \
    -header \
    -names "${SAMPLES[@]}" \
    -i "${PLUS_BEDS[@]}" \
    > "${PLUS_OUT}"

bedtools multiinter \
    -header \
    -names "${SAMPLES[@]}" \
    -i "${MINUS_BEDS[@]}" \
    > "${MINUS_OUT}"

validate_multiinter() {
    local path=$1
    awk -F '\t' -v n_samples="${#SAMPLES[@]}" '
        NR == 1 {
            if (NF != 5 + n_samples || $1 != "chrom" || $4 != "num" || $5 != "list") bad++
            next
        }
        {
            if (NF != 5 + n_samples || $2 < 0 || $3 <= $2 || $4 < 1 || $4 > n_samples) bad++
            binary_sum = 0
            for (i = 6; i <= 5 + n_samples; i++) {
                if ($i != 0 && $i != 1) bad++
                binary_sum += $i
            }
            if (binary_sum != $4) bad++
            rows++
        }
        END {
            if (rows == 0) bad++
            exit(bad > 0)
        }
    ' "${path}"
}

validate_multiinter "${PLUS_OUT}" || { echo "ERROR: plus multiinter validation failed" >&2; exit 1; }
validate_multiinter "${MINUS_OUT}" || { echo "ERROR: minus multiinter validation failed" >&2; exit 1; }

SUPPORT_SUMMARY="${WORK_DIR}/summary/bsubtilis_summit10_mapq10_min30_l200_d2_multiinter_support_summary.tsv"
printf "strand\tsupport_count\tn_intervals\n" > "${SUPPORT_SUMMARY}"

summarize_support() {
    local strand=$1
    local path=$2
    awk -F '\t' -v OFS='\t' -v strand="${strand}" '
        NR > 1 {count[$4]++}
        END {
            for (support = 1; support <= 4; support++) {
                print strand, support, count[support] + 0
            }
        }
    ' "${path}" >> "${SUPPORT_SUMMARY}"
}

summarize_support + "${PLUS_OUT}"
summarize_support - "${MINUS_OUT}"

PLUS_N=$(( $(wc -l < "${PLUS_OUT}") - 1 ))
MINUS_N=$(( $(wc -l < "${MINUS_OUT}") - 1 ))

{
    printf "metric\tvalue\n"
    printf "samples\t%d\n" "${#SAMPLES[@]}"
    printf "plus_multiinter_fragments\t%d\n" "${PLUS_N}"
    printf "minus_multiinter_fragments\t%d\n" "${MINUS_N}"
    printf "total_multiinter_fragments\t%d\n" "$((PLUS_N + MINUS_N))"
    printf "bedtools_version\t%s\n" "$(bedtools --version)"
    printf "status\tPASS\n"
} > "${WORK_DIR}/summary/multiinter_qc.tsv"

mv "${WORK_DIR}" "${OUT_DIR}"

echo "Support summary:"
cat "${OUT_DIR}/summary/bsubtilis_summit10_mapq10_min30_l200_d2_multiinter_support_summary.tsv"
echo "QC:"
cat "${OUT_DIR}/summary/multiinter_qc.tsv"
echo "Output: ${OUT_DIR}"
echo "Finish: $(date --iso-8601=seconds)"
