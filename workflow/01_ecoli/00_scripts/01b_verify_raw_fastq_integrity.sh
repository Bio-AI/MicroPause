#!/usr/bin/env bash
#SBATCH --job-name=raw_fastq_verify
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G

set -euo pipefail

: "${MICROPAUSE_ROOT:?Set MICROPAUSE_ROOT to the repository root}"
export MICROPAUSE_ROOT
: "${CONDA_PREFIX:?Activate ruiyan first}"
[[ "${CONDA_PREFIX##*/}" == "ruiyan" ]] || {
    echo "ERROR: Activate ruiyan first" >&2
    exit 2
}
[[ "$MICROPAUSE_ROOT" = /* && -f "$MICROPAUSE_ROOT/workflow/01_ecoli/00_scripts/01b_verify_raw_fastq_integrity.sh" ]] || {
    echo "ERROR: Invalid MICROPAUSE_ROOT" >&2
    exit 2
}

cd "$MICROPAUSE_ROOT/workflow"

SPECIES="${1:?Species directory required}"

python -u - "$SPECIES" <<'PY'
import csv
import gzip
import hashlib
import sys
from pathlib import Path

species = sys.argv[1]

expected_samples = {
    "01_ecoli": {
        "SRR24324338",
        "SRR24324339",
        "SRR24324340",
        "SRR1232430",
    },
    "02_bsub": {
        "SRR10987372",
        "SRR10987373",
        "SRR10987374",
    },
}

if species not in expected_samples:
    raise RuntimeError(f"Unexpected species: {species}")

root = Path(species) / "01_raw_data"
manifest = root / "raw_fastq_manifest.tsv"
fastq_dir = root / "fastq"

with manifest.open() as handle:
    rows = list(csv.DictReader(handle, delimiter="\t"))

samples = [row["sample"] for row in rows]

if len(samples) != len(set(samples)):
    raise RuntimeError("Duplicate sample in manifest")

if set(samples) != expected_samples[species]:
    raise RuntimeError("Unexpected sample inventory")

actual_files = {
    p.name for p in fastq_dir.glob("*.fastq.gz")
}

expected_files = {
    f"{sample}.fastq.gz" for sample in samples
}

if actual_files != expected_files:
    raise RuntimeError(
        f"FASTQ inventory mismatch: {actual_files ^ expected_files}"
    )

chunk_size = 8 * 1024 * 1024

print("=" * 60)
print("Species:", species)
print("FASTQ files:", len(rows))
print("=" * 60)

for row in rows:
    sample = row["sample"]
    path = fastq_dir / f"{sample}.fastq.gz"

    expected_size = int(row["compressed_bytes"])
    expected_sha = row["sha256"].lower()
    expected_reads = int(row["reads"])

    print(f"\n===== {sample} =====", flush=True)

    actual_size = path.stat().st_size

    if actual_size != expected_size:
        raise RuntimeError(
            f"{sample}: compressed file size mismatch"
        )

    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            data = handle.read(chunk_size)

            if not data:
                break

            digest.update(data)

    actual_sha = digest.hexdigest()

    if actual_sha != expected_sha:
        raise RuntimeError(
            f"{sample}: SHA256 mismatch "
            f"expected={expected_sha} actual={actual_sha}"
        )

    print("SHA256: PASS", flush=True)

    line_count = 0
    last_byte = None

    with gzip.open(path, "rb") as handle:
        while True:
            data = handle.read(chunk_size)

            if not data:
                break

            line_count += data.count(b"\n")
            last_byte = data[-1:]

    if last_byte != b"\n":
        raise RuntimeError(
            f"{sample}: FASTQ does not end with a newline"
        )

    if line_count % 4 != 0:
        raise RuntimeError(
            f"{sample}: FASTQ line count not divisible by 4"
        )

    actual_reads = line_count // 4

    if actual_reads != expected_reads:
        raise RuntimeError(
            f"{sample}: read count mismatch "
            f"expected={expected_reads} actual={actual_reads}"
        )

    print("Gzip integrity: PASS")
    print("FASTQ line count: PASS")
    print("Read count: PASS")
    print("Reads:", actual_reads)
    print("Compressed bytes:", actual_size)

print()
print("=" * 60)
print(f"ALL {species} RAW FASTQ INTEGRITY CHECKS PASSED")
print("=" * 60)
PY
