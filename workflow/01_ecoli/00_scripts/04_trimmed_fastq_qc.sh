#!/usr/bin/env bash
#SBATCH --job-name=ecoli_trimmed_fastq_qc
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=workflow/01_ecoli/00_logs/04_trimmed_fastq_qc_%j.log
#SBATCH --open-mode=truncate

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/01_ecoli/00_scripts/04_trimmed_fastq_qc.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

ROOT="$MICROPAUSE_ROOT/workflow/01_ecoli"

OUT="$ROOT/04_trimmed_fastq_qc"
FASTQC_OUT="$OUT/fastqc"

ENV="${CONDA_PREFIX:?Activate the ruiyan environment first}/bin"
FASTQC="$ENV/fastqc"
PIGZ="$ENV/pigz"

THREADS="${SLURM_CPUS_PER_TASK:-4}"

FASTQ_FILES=(
    "$ROOT/03_trimmed_fastq/bao2024/SRR24324338.trimmed.fastq.gz"
    "$ROOT/03_trimmed_fastq/bao2024/SRR24324339.trimmed.fastq.gz"
    "$ROOT/03_trimmed_fastq/bao2024/SRR24324340.trimmed.fastq.gz"
    "$ROOT/03_trimmed_fastq/larson2014/SRR1232430.trimmed.fastq.gz"
)

# Overwrite old Step 04 results
rm -rf "$FASTQC_OUT"

rm -f \
    "$OUT/basic_statistics.tsv" \
    "$OUT/fastqc_module_summary.tsv"

mkdir -p "$FASTQC_OUT"

echo "============================================================"
echo "05_zanting - E. coli"
echo "Step 04: trimmed FASTQ QC"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "Threads: $THREADS"
echo "============================================================"
echo

echo "===== Software versions ====="
"$FASTQC" --version
"$PIGZ" --version
echo

echo "===== Input validation ====="

for fq in "${FASTQ_FILES[@]}"; do

    if [[ ! -s "$fq" ]]; then
        echo "ERROR: missing or empty FASTQ:"
        echo "$fq"
        exit 1
    fi

    "$PIGZ" -t "$fq"

    echo "OK:"
    ls -lh "$fq"

done

echo
echo "===== Running FastQC ====="

"$FASTQC" \
    --threads "$THREADS" \
    --outdir "$FASTQC_OUT" \
    "${FASTQ_FILES[@]}"

echo
echo "FastQC completed."

python - "$FASTQC_OUT" "$OUT" <<'PY'
import csv
import os
import sys
import zipfile

fastqc_dir = sys.argv[1]
out_dir = sys.argv[2]

basic_out = os.path.join(
    out_dir,
    "basic_statistics.tsv"
)

module_out = os.path.join(
    out_dir,
    "fastqc_module_summary.tsv"
)

EXPECTED = {
    "SRR24324338.trimmed_fastqc.zip": ("SRR24324338", "Bao2024"),
    "SRR24324339.trimmed_fastqc.zip": ("SRR24324339", "Bao2024"),
    "SRR24324340.trimmed_fastqc.zip": ("SRR24324340", "Bao2024"),
    "SRR1232430.trimmed_fastqc.zip":  ("SRR1232430",  "Larson2014"),
}

found = {
    x for x in os.listdir(fastqc_dir)
    if x.endswith("_fastqc.zip")
}

expected = set(EXPECTED)

if found != expected:
    raise RuntimeError(
        "FastQC ZIP set does not match expected four samples.\n"
        f"Expected: {sorted(expected)}\n"
        f"Found:    {sorted(found)}"
    )

basic_rows = []
module_rows = []

for zip_name, (sample, source) in EXPECTED.items():

    zip_path = os.path.join(
        fastqc_dir,
        zip_name
    )

    with zipfile.ZipFile(zip_path) as z:

        members = [
            x for x in z.namelist()
            if x.endswith("/fastqc_data.txt")
        ]

        if len(members) != 1:
            raise RuntimeError(
                f"Could not uniquely locate "
                f"fastqc_data.txt in {zip_name}"
            )

        lines = z.read(
            members[0]
        ).decode(
            "utf-8",
            errors="replace"
        ).splitlines()

    total_sequences = ""
    sequence_length = ""
    gc_percent = ""

    for line in lines:

        if line.startswith("Total Sequences\t"):
            total_sequences = line.split(
                "\t", 1
            )[1]

        elif line.startswith("Sequence length\t"):
            sequence_length = line.split(
                "\t", 1
            )[1]

        elif line.startswith("%GC\t"):
            gc_percent = line.split(
                "\t", 1
            )[1]

        elif (
            line.startswith(">>")
            and not line.startswith(">>END_MODULE")
        ):

            fields = line[2:].split("\t")

            if len(fields) >= 2:
                module_rows.append([
                    sample,
                    source,
                    fields[0],
                    fields[1],
                ])

    if not all([
        total_sequences,
        sequence_length,
        gc_percent,
    ]):
        raise RuntimeError(
            f"Incomplete basic statistics: {sample}"
        )

    basic_rows.append([
        sample,
        source,
        total_sequences,
        sequence_length,
        gc_percent,
    ])

with open(
    basic_out,
    "w",
    newline=""
) as handle:

    writer = csv.writer(
        handle,
        delimiter="\t"
    )

    writer.writerow([
        "sample",
        "source",
        "total_sequences",
        "sequence_length",
        "gc_percent",
    ])

    writer.writerows(basic_rows)

with open(
    module_out,
    "w",
    newline=""
) as handle:

    writer = csv.writer(
        handle,
        delimiter="\t"
    )

    writer.writerow([
        "sample",
        "source",
        "module",
        "status",
    ])

    writer.writerows(module_rows)

print("Created:")
print(basic_out)
print(module_out)
PY

echo
echo "===== Basic statistics ====="

column -t -s $'\t' \
"$OUT/basic_statistics.tsv" \
|| cat "$OUT/basic_statistics.tsv"

echo
echo "===== FastQC module summary ====="

cat "$OUT/fastqc_module_summary.tsv"

echo
echo "===== Output files ====="

ls -lh "$FASTQC_OUT"

echo
echo "============================================================"
echo "STEP 04 PASS"
echo "Trimmed FASTQ QC completed for all four samples."
echo "End time: $(date)"
echo "============================================================"
