#!/usr/bin/env bash
#SBATCH --job-name=ecoli_extract_3prime_ends
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=workflow/01_ecoli/00_logs/07_extract_3prime_ends_%j.log
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/01_ecoli/00_scripts/07_extract_3prime_ends.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

export LC_ALL=C

ROOT="$MICROPAUSE_ROOT/workflow/01_ecoli"

IN="$ROOT/05_alignment"
OUT="$ROOT/06_3prime_ends"

ENV="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin"

SAMTOOLS="$ENV/samtools"
BEDTOOLS="$ENV/bedtools"
PIGZ="$ENV/pigz"

THREADS="${SLURM_CPUS_PER_TASK:-4}"

GENOME_CONTIG="NC_000913.3"
GENOME_LENGTH=4641652

SAMPLES=(
    SRR24324338
    SRR24324339
    SRR24324340
    SRR1232430
)

mkdir -p "$OUT"

TMP="$OUT/.tmp_${SLURM_JOB_ID:-$$}"

rm -rf "$TMP"
mkdir -p "$TMP"


echo "============================================================"
echo "05_zanting - E. coli"
echo "Step 07: extract nascent-RNA 3-prime ends"
echo "Reference: NC_000913.3"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "Threads: $THREADS"
echo "============================================================"
echo


echo "===== Software versions ====="

"$SAMTOOLS" --version | head -n 2
"$BEDTOOLS" --version
"$PIGZ" --version

echo


# ============================================================
# Validate all BAM inputs before replacing Step 07 outputs
# ============================================================

echo "===== BAM input validation ====="

for acc in "${SAMPLES[@]}"; do

    BAM="$IN/${acc}.sorted.bam"
    BAI="$BAM.bai"

    if [[ ! -s "$BAM" ]]; then
        echo "ERROR: BAM missing or empty:"
        echo "$BAM"
        exit 1
    fi

    if [[ ! -s "$BAI" ]]; then
        echo "ERROR: BAM index missing or empty:"
        echo "$BAI"
        exit 1
    fi

    "$SAMTOOLS" quickcheck -v "$BAM"

    echo "OK: $acc"

done

echo "Input set: PASS"
echo


# ============================================================
# Clear canonical Step 07 outputs
# ============================================================

rm -f \
    "$OUT"/*.3prime_counts.tsv.gz \
    "$OUT/3prime_end_summary.tsv"


SUMMARY="$OUT/3prime_end_summary.tsv"

printf \
"sample\tstudy\tfinal_bam_reads\tcounted_3prime_ends\trna_plus_ends\trna_minus_ends\tdistinct_strand_positions\n" \
> "$SUMMARY"


extract_3prime() {

    local acc="$1"
    local study="$2"

    local bam="$IN/${acc}.sorted.bam"

    local tmp_out="$TMP/${acc}.3prime_counts.tsv.gz"
    local final_out="$OUT/${acc}.3prime_counts.tsv.gz"

    echo
    echo "============================================================"
    echo "Sample: $acc"
    echo "Study:  $study"
    echo "============================================================"

    local final_bam_reads

    final_bam_reads=$(
        "$SAMTOOLS" view -c -F 4 "$bam"
    )

    echo "Final BAM reads: $final_bam_reads"


    # --------------------------------------------------------
    # NET-seq orientation
    #
    # sequencing-read 5' end = nascent-RNA 3' end
    #
    # BAM + -> RNA transcription strand -
    # BAM - -> RNA transcription strand +
    #
    # BED is 0-based half-open.
    # Output coordinate is genomic 1-based.
    # --------------------------------------------------------

    "$SAMTOOLS" view -bh -F 4 "$bam" \
    | "$BEDTOOLS" bamtobed -i stdin \
    | awk 'BEGIN{OFS="\t"}
           $6=="+" {print $1,$2+1,"-",1}
           $6=="-" {print $1,$3,"+",1}' \
    | sort \
        --parallel="$THREADS" \
        -S 8G \
        -T "$TMP" \
        -k1,1 \
        -k3,3 \
        -k2,2n \
    | awk '
        BEGIN {
            OFS="\t"
            print "chrom","position_1based","transcription_strand","count"
        }

        NR==1 {
            chr=$1
            pos=$2
            strand=$3
            count=1
            next
        }

        $1==chr && $2==pos && $3==strand {
            count++
            next
        }

        {
            print chr,pos,strand,count
            chr=$1
            pos=$2
            strand=$3
            count=1
        }

        END {
            if (NR > 0) {
                print chr,pos,strand,count
            }
        }
      ' \
    | "$PIGZ" -p "$THREADS" -c \
    > "$tmp_out"


    if [[ ! -s "$tmp_out" ]]; then
        echo "ERROR: 3-prime output missing or empty:"
        echo "$tmp_out"
        exit 1
    fi

    "$PIGZ" -t "$tmp_out"


    # --------------------------------------------------------
    # Audit
    # --------------------------------------------------------

    local stats

    stats=$(
        "$PIGZ" -dc "$tmp_out" \
        | awk \
            -v genome="$GENOME_LENGTH" \
            -v contig="$GENOME_CONTIG" '
            BEGIN {
                total=0
                plus=0
                minus=0
                distinct=0
                bad=0
            }

            NR>1 {
                if ($1 != contig) {
                    bad++
                }

                if ($2 < 1 || $2 > genome) {
                    bad++
                }

                if ($3 != "+" && $3 != "-") {
                    bad++
                }

                if ($4 < 1) {
                    bad++
                }

                total += $4
                distinct++

                if ($3=="+") {
                    plus += $4
                }

                if ($3=="-") {
                    minus += $4
                }
            }

            END {
                printf "%d\t%d\t%d\t%d\t%d",
                    total,
                    plus,
                    minus,
                    distinct,
                    bad
            }
        '
    )


    local counted plus minus distinct bad

    IFS=$'\t' read \
        counted plus minus distinct bad \
        <<< "$stats"


    if [[ "$bad" -ne 0 ]]; then
        echo "ERROR: invalid 3-prime records: $bad"
        exit 1
    fi


    if [[ "$counted" -ne "$final_bam_reads" ]]; then
        echo "ERROR: one-read/one-end audit failed"
        echo "Final BAM reads      = $final_bam_reads"
        echo "Counted 3-prime ends = $counted"
        exit 1
    fi


    mv -f "$tmp_out" "$final_out"


    printf \
        "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
        "$acc" \
        "$study" \
        "$final_bam_reads" \
        "$counted" \
        "$plus" \
        "$minus" \
        "$distinct" \
        >> "$SUMMARY"


    echo "Counted 3-prime ends:      $counted"
    echo "RNA + strand ends:         $plus"
    echo "RNA - strand ends:         $minus"
    echo "Distinct strand positions: $distinct"

    echo
    echo "Output:"
    ls -lh "$final_out"
}


extract_3prime SRR24324338 Bao2024
extract_3prime SRR24324339 Bao2024
extract_3prime SRR24324340 Bao2024
extract_3prime SRR1232430 Larson2014


rm -rf "$TMP"


echo
echo "===== 3-prime end summary ====="

column -t -s $'\t' "$SUMMARY" \
    || cat "$SUMMARY"


echo
echo "===== Final files ====="

for acc in "${SAMPLES[@]}"; do

    F="$OUT/${acc}.3prime_counts.tsv.gz"

    if [[ ! -s "$F" ]]; then
        echo "ERROR: missing final output:"
        echo "$F"
        exit 1
    fi

    "$PIGZ" -t "$F"

    ls -lh "$F"

done


echo
echo "============================================================"
echo "STEP 07 PASS"
echo "Nascent-RNA 3-prime ends extracted for all four profiles."
echo "End time: $(date)"
echo "============================================================"
