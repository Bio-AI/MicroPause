#!/bin/bash
#SBATCH --job-name=bsub_cons2_v1
#SBATCH --partition=bio
#SBATCH --time=00:30:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=/home/szhao/log/codex_jobs/bsub_cons2_v1_%j.out
#SBATCH --error=/home/szhao/log/codex_jobs/bsub_cons2_v1_%j.err

set -euo pipefail

PROJECT=/data/szhao_data/03_Bacterial/species/bsubtilis
INPUT_DIR="${PROJECT}/results/multiinter_summit10_mapq10_min30_l200_d2_v1"
OUT_DIR="${PROJECT}/results/consensus_support2_summit10_mapq10_min30_l200_d2_v1"
WORK_DIR="${OUT_DIR}.work_${SLURM_JOB_ID:-manual}"

PLUS_INPUT="${INPUT_DIR}/bsubtilis_plus.summit10.mapq10.min30.l200.d2.multiinter.tsv"
MINUS_INPUT="${INPUT_DIR}/bsubtilis_minus.summit10.mapq10.min30.l200.d2.multiinter.tsv"

case "${OUT_DIR}" in
    "${PROJECT}"/results/*) ;;
    *) echo "ERROR: output path escaped project results tree: ${OUT_DIR}" >&2; exit 1 ;;
esac

for input in "${PLUS_INPUT}" "${MINUS_INPUT}"; do
    if [[ ! -s "${input}" ]]; then
        echo "ERROR: missing or empty input: ${input}" >&2
        exit 1
    fi
    if [[ -L "${input}" ]]; then
        echo "ERROR: symlink input is not permitted: ${input}" >&2
        exit 1
    fi
done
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

PLUS_FRAG="${WORK_DIR}/bsubtilis_plus.summit10.mapq10.min30.l200.d2.support_ge2.fragments.bed"
MINUS_FRAG="${WORK_DIR}/bsubtilis_minus.summit10.mapq10.min30.l200.d2.support_ge2.fragments.bed"
COMBINED_FRAG="${WORK_DIR}/bsubtilis_summit10.mapq10.min30.l200.d2.support_ge2.fragments.combined.bed"
MERGED_EVENTS="${WORK_DIR}/bsubtilis_summit10.mapq10.min30.l200.d2.support_ge2.events.merged.bed"

echo "Start: $(date --iso-8601=seconds)"
echo "Host: $(hostname)"
echo "Bedtools: $(bedtools --version)"
echo "Scope: support>=2 fragments, strand-aware merging, and QC only"

awk 'BEGIN{OFS="\t"} NR>1 && $4>=2 {print $1,$2,$3,$4,".","+"}' \
    "${PLUS_INPUT}" > "${PLUS_FRAG}"

awk 'BEGIN{OFS="\t"} NR>1 && $4>=2 {print $1,$2,$3,$4,".","-"}' \
    "${MINUS_INPUT}" > "${MINUS_FRAG}"

cat "${PLUS_FRAG}" "${MINUS_FRAG}" \
    | sort -k1,1 -k2,2n -k3,3n -k6,6 \
    > "${COMBINED_FRAG}"

bedtools merge -s \
    -i "${COMBINED_FRAG}" \
    -c 4,6 \
    -o max,distinct \
    | awk 'BEGIN{OFS="\t"} {print $1,$2,$3,"summit10_l200_consensus_event_"NR,$4,$5}' \
    > "${MERGED_EVENTS}"

validate_fragments() {
    local path=$1
    local expected_strand=${2:-}
    awk -F '\t' -v expected_strand="${expected_strand}" '
        {
            if (NF != 6 || $2 < 0 || $3 <= $2 || $4 < 2 || $4 > 4 || ($6 != "+" && $6 != "-")) bad++
            if (expected_strand != "" && $6 != expected_strand) bad++
            key = $1 SUBSEP $6
            if (key in last_start && ($2 < last_start[key] || ($2 == last_start[key] && $3 < last_end[key]))) bad++
            last_start[key] = $2
            last_end[key] = $3
            rows++
        }
        END {if (rows == 0) bad++; exit(bad > 0)}
    ' "${path}"
}

validate_fragments "${PLUS_FRAG}" + || { echo "ERROR: plus fragment validation failed" >&2; exit 1; }
validate_fragments "${MINUS_FRAG}" - || { echo "ERROR: minus fragment validation failed" >&2; exit 1; }
validate_fragments "${COMBINED_FRAG}" || { echo "ERROR: combined fragment validation failed" >&2; exit 1; }

awk -F '\t' '
    {
        if (NF != 6 || $2 < 0 || $3 <= $2 || $5 < 2 || $5 > 4 || ($6 != "+" && $6 != "-")) bad++
        key = $1 SUBSEP $6
        if (key in previous_end && $2 <= previous_end[key]) bad++
        previous_end[key] = $3
        rows++
    }
    END {if (rows == 0) bad++; exit(bad > 0)}
' "${MERGED_EVENTS}" || { echo "ERROR: merged-event validation failed" >&2; exit 1; }

PLUS_SOURCE_N=$(awk 'NR>1 && $4>=2 {n++} END{print n+0}' "${PLUS_INPUT}")
MINUS_SOURCE_N=$(awk 'NR>1 && $4>=2 {n++} END{print n+0}' "${MINUS_INPUT}")
PLUS_N=$(wc -l < "${PLUS_FRAG}")
MINUS_N=$(wc -l < "${MINUS_FRAG}")
COMBINED_N=$(wc -l < "${COMBINED_FRAG}")
EVENT_N=$(wc -l < "${MERGED_EVENTS}")

if [[ "${PLUS_N}" -ne "${PLUS_SOURCE_N}" || "${MINUS_N}" -ne "${MINUS_SOURCE_N}" ]]; then
    echo "ERROR: support>=2 source-to-fragment reconciliation failed" >&2
    exit 1
fi
if [[ "${COMBINED_N}" -ne $((PLUS_N + MINUS_N)) ]]; then
    echo "ERROR: combined fragment reconciliation failed" >&2
    exit 1
fi
if [[ "${EVENT_N}" -gt "${COMBINED_N}" ]]; then
    echo "ERROR: merged event count exceeds fragment count" >&2
    exit 1
fi

FRAG_SUPPORT="${WORK_DIR}/summary/support_ge2_fragment_support_distribution.tsv"
{
    printf "strand\tsupport_count\tn_fragments\n"
    awk -F '\t' -v OFS='\t' -v strand='+' '{count[$4]++} END{for(i=2;i<=4;i++) print strand,i,count[i]+0}' "${PLUS_FRAG}"
    awk -F '\t' -v OFS='\t' -v strand='-' '{count[$4]++} END{for(i=2;i<=4;i++) print strand,i,count[i]+0}' "${MINUS_FRAG}"
} > "${FRAG_SUPPORT}"

EVENT_SUPPORT="${WORK_DIR}/summary/merged_event_max_support_distribution.tsv"
{
    printf "strand\tmax_support_count\tn_events\n"
    awk -F '\t' -v OFS='\t' '
        {count[$6 SUBSEP $5]++}
        END {
            split("+ -", strand_order, " ")
            for (s=1;s<=2;s++) for(i=2;i<=4;i++) print strand_order[s],i,count[strand_order[s] SUBSEP i]+0
        }
    ' "${MERGED_EVENTS}"
} > "${EVENT_SUPPORT}"

length_distribution() {
    local input=$1
    local output=$2
    local label=$3
    awk -F '\t' -v OFS='\t' -v label="${label}" '
        {
            len=$3-$2
            total++
            if (len==1) bin="1 bp"
            else if (len<=5) bin="2-5 bp"
            else if (len<=10) bin="6-10 bp"
            else if (len<=20) bin="11-20 bp"
            else if (len<=50) bin="21-50 bp"
            else if (len<=100) bin="51-100 bp"
            else if (len<=200) bin="101-200 bp"
            else bin=">200 bp"
            count[bin]++
        }
        END {
            print "bin",label,"percent"
            split("1 bp|2-5 bp|6-10 bp|11-20 bp|21-50 bp|51-100 bp|101-200 bp|>200 bp", order, "|")
            for (i=1;i<=8;i++) {
                b=order[i]
                n=count[b]+0
                pct=(total>0 ? 100*n/total : 0)
                printf "%s\t%d\t%.2f%%\n",b,n,pct
            }
            printf "total\t%d\t100.00%%\n",total
        }
    ' "${input}" > "${output}"
}

length_distribution "${COMBINED_FRAG}" \
    "${WORK_DIR}/summary/support_ge2_fragments_length_distribution.tsv" n_fragments
length_distribution "${MERGED_EVENTS}" \
    "${WORK_DIR}/summary/support_ge2_merged_events_length_distribution.tsv" n_events

{
    printf "metric\tvalue\n"
    printf "support_threshold\t2\n"
    printf "plus_support_ge2_fragments\t%d\n" "${PLUS_N}"
    printf "minus_support_ge2_fragments\t%d\n" "${MINUS_N}"
    printf "combined_support_ge2_fragments\t%d\n" "${COMBINED_N}"
    printf "merged_consensus_events\t%d\n" "${EVENT_N}"
    printf "merge_rule\tbedtools_merge_stranded_bookended\n"
    printf "bedtools_version\t%s\n" "$(bedtools --version)"
    printf "status\tPASS\n"
} > "${WORK_DIR}/summary/consensus_support2_qc.tsv"

mv "${WORK_DIR}" "${OUT_DIR}"

echo "QC:"
cat "${OUT_DIR}/summary/consensus_support2_qc.tsv"
echo "Fragment support distribution:"
cat "${OUT_DIR}/summary/support_ge2_fragment_support_distribution.tsv"
echo "Merged-event length distribution:"
cat "${OUT_DIR}/summary/support_ge2_merged_events_length_distribution.tsv"
echo "Output: ${OUT_DIR}"
echo "Finish: $(date --iso-8601=seconds)"
