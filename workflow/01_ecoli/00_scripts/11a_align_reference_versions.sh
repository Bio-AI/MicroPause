#!/usr/bin/env bash
#SBATCH --job-name=ecoli_ref_liftover
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=workflow/01_ecoli/00_logs/11a_align_reference_versions_%j.log
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/01_ecoli/00_scripts/11a_align_reference_versions.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

ROOT="$MICROPAUSE_ROOT/workflow/01_ecoli"
REF="$ROOT/00_reference"

OLD="$REF/Ecoli_MG1655_U00096.2.fa"
NEW="$REF/Ecoli_MG1655_NC_000913.3.fa"

OUT="$REF/U00096.2_to_NC_000913.3.paf"

MINIMAP2="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin/minimap2"

OLD_LENGTH=4639675
NEW_LENGTH=4641652


echo "============================================================"
echo "05_zanting - E. coli"
echo "Step 11a: reference-to-reference alignment"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "============================================================"
echo


# ------------------------------------------------------------
# Input validation
# ------------------------------------------------------------

echo "===== Input validation ====="

for f in "$OLD" "$NEW"; do

    if [[ ! -s "$f" ]]; then
        echo "ERROR: missing or empty reference:"
        echo "$f"
        exit 1
    fi

done


if [[ ! -x "$MINIMAP2" ]]; then
    echo "ERROR: minimap2 not executable:"
    echo "$MINIMAP2"
    exit 1
fi


echo "Old reference: U00096.2"
echo "New reference: NC_000913.3"
echo

echo "minimap2:"
"$MINIMAP2" --version
echo


# ------------------------------------------------------------
# Reference-to-reference alignment
#
# Same alignment strategy as the validated previous workflow.
#
# Target = NC_000913.3
# Query  = U00096.2
# ------------------------------------------------------------

TMP="${OUT}.tmp.$$"

trap 'rm -f "$TMP"' EXIT


echo "===== Reference alignment ====="

"$MINIMAP2" \
    -x asm5 \
    --secondary=no \
    -c \
    --cs=long \
    -t "${SLURM_CPUS_PER_TASK:-4}" \
    "$NEW" \
    "$OLD" \
    > "$TMP"


if [[ ! -s "$TMP" ]]; then
    echo "ERROR: minimap2 produced empty PAF"
    exit 1
fi


# ------------------------------------------------------------
# PAF validation
# ------------------------------------------------------------

echo
echo "===== PAF validation ====="


N_RECORDS=$(wc -l < "$TMP")

echo "Alignment records: $N_RECORDS"


if [[ "$N_RECORDS" -ne 1 ]]; then
    echo "ERROR: expected exactly one primary alignment record"
    exit 1
fi


awk \
    -v old_len="$OLD_LENGTH" \
    -v new_len="$NEW_LENGTH" \
'
BEGIN {
    FS = OFS = "\t"
}

{
    if ($1 != "U00096.2") {
        print "ERROR: unexpected query:", $1 > "/dev/stderr"
        exit 1
    }

    if ($2 != old_len) {
        print "ERROR: unexpected query length:", $2 > "/dev/stderr"
        exit 1
    }

    if ($3 != 0 || $4 != old_len) {
        print "ERROR: old reference not fully aligned" > "/dev/stderr"
        exit 1
    }

    if ($5 != "+") {
        print "ERROR: expected plus-strand alignment" > "/dev/stderr"
        exit 1
    }

    if ($6 != "NC_000913.3") {
        print "ERROR: unexpected target:", $6 > "/dev/stderr"
        exit 1
    }

    if ($7 != new_len) {
        print "ERROR: unexpected target length:", $7 > "/dev/stderr"
        exit 1
    }

    if ($8 != 0 || $9 != new_len) {
        print "ERROR: new reference not fully aligned" > "/dev/stderr"
        exit 1
    }

    if ($12 != 60) {
        print "ERROR: unexpected MAPQ:", $12 > "/dev/stderr"
        exit 1
    }

    has_cg = 0

    for (i = 13; i <= NF; i++) {
        if ($i ~ /^cg:Z:/) {
            has_cg = 1
        }
    }

    if (!has_cg) {
        print "ERROR: cg:Z CIGAR tag missing" > "/dev/stderr"
        exit 1
    }
}
' "$TMP"


echo "PAF structural validation: PASS"


# Only replace canonical output after all QC passes.
mv "$TMP" "$OUT"

trap - EXIT


echo
echo "===== Primary alignment fields ====="

awk '
BEGIN {
    FS = OFS = "\t"
}
{
    print \
        "query=" $1,
        "qlen=" $2,
        "qstart=" $3,
        "qend=" $4,
        "strand=" $5,
        "target=" $6,
        "tlen=" $7,
        "tstart=" $8,
        "tend=" $9,
        "matches=" $10,
        "alnlen=" $11,
        "MAPQ=" $12
}
' "$OUT"


echo
echo "===== Output ====="

ls -lh "$OUT"

echo
sha256sum "$OUT"


echo
echo "============================================================"
echo "STEP 11a PASS"
echo "U00096.2 aligned to NC_000913.3."
echo "No pause sites were filtered in this step."
echo "End time: $(date)"
echo "============================================================"
