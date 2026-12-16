#!/usr/bin/env bash
#SBATCH --job-name=bsub_3prime
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=workflow/02_bsub/00_logs/07_extract_3prime_ends_%j.log

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/02_bsub/00_scripts/07_extract_3prime_ends.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

ROOT="$MICROPAUSE_ROOT/workflow/02_bsub"

IN="$ROOT/05_alignment"
OUT="$ROOT/06_3prime_ends"
TMP="$OUT/.tmp"

SAMTOOLS="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin/samtools"
BEDTOOLS="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin/bedtools"

GENOME_LENGTH=4215606

SAMPLES=(
    SRR10987372
    SRR10987373
    SRR10987374
)

mkdir -p "$OUT" "$TMP"

echo "============================================================"
echo "05_zanting - B. subtilis"
echo "Step 07: extract nascent-RNA 3-prime ends"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "============================================================"

echo
echo "===== Software ====="

if [[ ! -x "$SAMTOOLS" ]]; then
    echo "ERROR: samtools not found:"
    echo "$SAMTOOLS"
    exit 1
fi

if [[ ! -x "$BEDTOOLS" ]]; then
    echo "ERROR: bedtools not found:"
    echo "$BEDTOOLS"
    exit 1
fi

"$SAMTOOLS" --version | head -1
"$BEDTOOLS" --version

echo
echo "===== Coordinate convention ====="
echo "BAM + alignment -> RNA - strand"
echo "BAM - alignment -> RNA + strand"
echo "Sequencing-read 5-prime end = nascent-RNA 3-prime end"
echo "Output genomic position = 1-based"
echo "This genomic position represents the pause nucleotide / RNA 3-prime nucleotide (-1)."

SUMMARY="$OUT/3prime_end_summary.tsv"

printf \
"sample\tmapped_reads\tcounted_3prime_ends\tplus_ends\tminus_ends\tdistinct_positions\n" \
> "$SUMMARY"

extract_3prime() {

    local acc="$1"
    local bam="$IN/${acc}.sorted.bam"
    local out="$OUT/${acc}.3prime_counts.tsv.gz"

    if [[ ! -s "$bam" ]]; then
        echo "ERROR: BAM not found:"
        echo "$bam"
        exit 1
    fi

    echo
    echo "============================================================"
    echo "Sample: $acc"
    echo "============================================================"

    "$SAMTOOLS" quickcheck -v "$bam"

    mapped=$(
        "$SAMTOOLS" view \
            -c \
            -F 4 \
            "$bam"
    )

    echo "Mapped reads: $mapped"

    #
    # RNET-seq library orientation:
    #
    # sequencing-read 5' end = nascent-RNA 3' end
    #
    # BAM '+' alignment -> RNA '-' strand
    # BAM '-' alignment -> RNA '+' strand
    #
    # BED coordinates:
    #   0-based, half-open
    #
    # Final output:
    #   position_1based = genomic coordinate of nascent RNA 3' end
    #

    "$SAMTOOLS" view \
        -bh \
        -F 4 \
        "$bam" \
    | "$BEDTOOLS" bamtobed -i stdin \
    | awk '
        BEGIN {
            OFS="\t"
        }

        $6=="+" {
            # BAM/bed + alignment:
            # sequencing-read 5prime = BED start
            # convert 0-based start to 1-based coordinate
            print $1, $2+1, "-", 1
        }

        $6=="-" {
            # BAM/bed - alignment:
            # sequencing-read 5prime = BED end-1 in 0-based coordinates
            # corresponding 1-based coordinate = BED end
            print $1, $3, "+", 1
        }
      ' \
    | sort \
        --parallel=4 \
        -S 8G \
        -T "$TMP" \
        -k1,1 \
        -k3,3 \
        -k2,2n \
    | awk '
        BEGIN {
            OFS="\t"
            print "chrom", "position_1based", "transcription_strand", "count"
        }

        {
            if (have &&
                $1==chr &&
                $2==pos &&
                $3==strand) {

                count++

            } else {

                if (have) {
                    print chr, pos, strand, count
                }

                chr=$1
                pos=$2
                strand=$3
                count=1
                have=1
            }
        }

        END {
            if (have) {
                print chr, pos, strand, count
            }
        }
      ' \
    | gzip -c \
    > "$out"

    stats=$(
        gzip -cd "$out" |
        awk -v genome="$GENOME_LENGTH" '
            BEGIN {
                total=0
                plus=0
                minus=0
                positions=0
                bad=0
                badstrand=0
            }

            NR>1 {

                if ($2 < 1 || $2 > genome) {
                    bad++
                }

                if ($3!="+" && $3!="-") {
                    badstrand++
                }

                total += $4
                positions++

                if ($3=="+") plus += $4
                else if ($3=="-") minus += $4
            }

            END {
                printf "%d\t%d\t%d\t%d\t%d\t%d",
                    total,
                    plus,
                    minus,
                    positions,
                    bad,
                    badstrand
            }
        '
    )

    IFS=$'\t' read \
        counted plus minus positions bad badstrand \
        <<< "$stats"

    if [[ "$bad" -ne 0 ]]; then
        echo "ERROR: Out-of-range genomic coordinates: $bad"
        exit 1
    fi

    if [[ "$badstrand" -ne 0 ]]; then
        echo "ERROR: Invalid transcription strands: $badstrand"
        exit 1
    fi

    if [[ "$counted" -ne "$mapped" ]]; then
        echo "ERROR: mapped-read / 3-prime-end mismatch"
        echo "Mapped reads:        $mapped"
        echo "Counted 3-prime ends: $counted"
        exit 1
    fi

    if [[ $((plus + minus)) -ne "$counted" ]]; then
        echo "ERROR: strand counts do not sum to total"
        exit 1
    fi

    printf \
        "%s\t%s\t%s\t%s\t%s\t%s\n" \
        "$acc" \
        "$mapped" \
        "$counted" \
        "$plus" \
        "$minus" \
        "$positions" \
        >> "$SUMMARY"

    echo "Counted 3-prime ends: $counted"
    echo "RNA + strand:         $plus"
    echo "RNA - strand:         $minus"
    echo "Distinct positions:   $positions"

    echo
    echo "Output:"
    ls -lh "$out"

    echo
    echo "Completed: $acc"
}

for acc in "${SAMPLES[@]}"; do
    extract_3prime "$acc"
done

rm -rf "$TMP"

echo
echo "============================================================"
echo "Final 3-prime-end summary"
echo "============================================================"

column -t -s $'\t' "$SUMMARY" || cat "$SUMMARY"

echo
echo "===== Final output files ====="

find "$OUT" \
    -maxdepth 1 \
    -type f \
    -printf '%f\t%s bytes\n' \
    | sort

echo
echo "============================================================"
echo "STEP 07 3-PRIME-END EXTRACTION PASS"
echo "End time: $(date)"
echo "============================================================"
