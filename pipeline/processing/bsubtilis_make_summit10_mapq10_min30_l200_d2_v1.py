#!/usr/bin/env python3

import csv
import gzip
import os
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path


PROJECT = Path("/data/szhao_data/03_Bacterial/species/bsubtilis")
COUNT_DIR = PROJECT / "signals" / "rna3end_counts_mapq10_v1"
PARACLU_DIR = PROJECT / "results" / "paraclu_mapq10_min30_l200_d2_v1"
OUTBASE = PROJECT / "results" / "summit10_mapq10_min30_l200_d2_v1"
BEDDIR = OUTBASE / "per_sample_bed"
QCDIR = OUTBASE / "per_sample_qc"
REF_FAI = PROJECT / "ref" / "bsubtilis_168_NC_000964.3.fna.fai"
HALF = 10
SAMPLES = {"SRR1232437", "SRR10987372", "SRR10987373", "SRR10987374"}


def reference_lengths(path):
    lengths = {}
    with path.open() as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            lengths[fields[0]] = int(fields[1])
    return lengths


def load_signal(path):
    signals = defaultdict(list)
    previous_key = None
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 4:
                raise RuntimeError("Malformed count row: " + line.rstrip("\n"))
            chrom, strand, position_text, count_text = fields
            position = int(position_text)
            count = int(count_text)
            key = (chrom, strand, position)
            if previous_key is not None and key < previous_key:
                raise RuntimeError("Counts input is not sorted")
            previous_key = key
            signals[(chrom, strand)].append((position, count))

    indexed = {}
    for key, values in signals.items():
        positions = [value[0] for value in values]
        counts = [value[1] for value in values]
        indexed[key] = (positions, counts)
    return indexed


def find_summit(indexed_signal, chrom, strand, start, end):
    key = (chrom, strand)
    if key not in indexed_signal:
        return None, None, 0

    positions, counts = indexed_signal[key]
    left = bisect_left(positions, start)
    right = bisect_right(positions, end)
    if left >= right:
        return None, None, 0

    center = (start + end) / 2.0
    best_position = None
    best_count = None
    best_distance = None
    tied_maximum_count = 0

    maximum_count = max(counts[left:right])
    for index in range(left, right):
        position = positions[index]
        count = counts[index]
        if count == maximum_count:
            tied_maximum_count += 1
        distance = abs(position - center)
        if (
            best_count is None
            or count > best_count
            or (count == best_count and distance < best_distance)
        ):
            best_position = position
            best_count = count
            best_distance = distance

    return best_position, best_count, tied_maximum_count


def atomic_write_bed(path, rows):
    temporary = Path(str(path) + ".tmp")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write("\t".join(map(str, row)) + "\n")
    os.replace(temporary, path)


def atomic_write_qc(path, row):
    temporary = Path(str(path) + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row), delimiter="\t")
        writer.writeheader()
        writer.writerow(row)
    os.replace(temporary, path)


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in SAMPLES:
        sys.exit("Usage: bsubtilis_make_summit10_mapq10_min30_l200_d2_v1.py SAMPLE")

    sample = sys.argv[1]
    count_file = COUNT_DIR / (sample + ".rna3end.counts.tsv.gz")
    cut_file = PARACLU_DIR / (
        sample + ".rna3end.mapq10.paraclu.min30.l200.d2.cut.tsv"
    )
    plus_out = BEDDIR / (sample + ".summit10.mapq10.min30.l200.d2.plus.bed")
    minus_out = BEDDIR / (sample + ".summit10.mapq10.min30.l200.d2.minus.bed")
    qc_out = QCDIR / (sample + ".summit10.mapq10.min30.l200.d2.qc.tsv")

    for path in (count_file, cut_file, REF_FAI):
        if not path.is_file():
            sys.exit("Missing input: " + str(path))
    for path in (plus_out, minus_out, qc_out):
        if path.exists():
            sys.exit("Refusing to overwrite existing output: " + str(path))

    BEDDIR.mkdir(parents=True, exist_ok=True)
    QCDIR.mkdir(parents=True, exist_ok=True)
    chrom_lengths = reference_lengths(REF_FAI)
    indexed_signal = load_signal(count_file)

    plus_records = []
    minus_records = []
    clusters = 0
    missing = 0
    clipped_windows = 0
    tied_summits = 0
    malformed_clusters = 0

    with cut_file.open() as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 8:
                malformed_clusters += 1
                continue

            clusters += 1
            chrom = fields[0]
            strand = fields[1]
            start = int(fields[2])
            end = int(fields[3])
            if chrom not in chrom_lengths:
                raise RuntimeError("Chromosome absent from reference: " + chrom)
            if strand not in {"+", "-"}:
                raise RuntimeError("Unexpected cluster strand: " + strand)

            summit_position, summit_count, tie_count = find_summit(
                indexed_signal, chrom, strand, start, end
            )
            if summit_position is None:
                summit_position = int(round((start + end) / 2.0))
                summit_count = 0
                missing += 1
            if tie_count > 1:
                tied_summits += 1

            summit0 = summit_position - 1
            bed_start = max(0, summit0 - HALF)
            bed_end = min(chrom_lengths[chrom], summit0 + HALF + 1)
            if bed_start != summit0 - HALF or bed_end != summit0 + HALF + 1:
                clipped_windows += 1
            if bed_end <= bed_start:
                raise RuntimeError("Invalid BED interval")

            name = sample + "_summit_" + str(clusters)
            record = [chrom, bed_start, bed_end, name, summit_count, strand]
            if strand == "+":
                plus_records.append(record)
            else:
                minus_records.append(record)

    plus_records.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    minus_records.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    if clusters != len(plus_records) + len(minus_records):
        raise RuntimeError("Cluster-to-summit reconciliation failed")

    atomic_write_bed(plus_out, plus_records)
    atomic_write_bed(minus_out, minus_records)
    qc_row = {
        "sample": sample,
        "l200_d2_clusters": clusters,
        "summit10_records": len(plus_records) + len(minus_records),
        "plus_summit10_records": len(plus_records),
        "minus_summit10_records": len(minus_records),
        "missing_summit": missing,
        "clusters_with_tied_maximum": tied_summits,
        "boundary_clipped_windows": clipped_windows,
        "malformed_cluster_rows": malformed_clusters,
        "half_window_bp": HALF,
        "expected_internal_bed_length": 2 * HALF + 1,
        "tie_rule": "highest_count_then_closest_to_cluster_center_then_lower_position",
        "coordinate_rule": "paraclu_1based_inclusive_to_BED_0based_half_open",
        "plus_bed": str(plus_out),
        "minus_bed": str(minus_out),
        "status": "PASS",
    }
    atomic_write_qc(qc_out, qc_row)

    print("sample=" + sample)
    print("l200_d2_clusters=" + str(clusters))
    print("summit10_records=" + str(len(plus_records) + len(minus_records)))
    print("plus_summit10_records=" + str(len(plus_records)))
    print("minus_summit10_records=" + str(len(minus_records)))
    print("missing_summit=" + str(missing))
    print("clusters_with_tied_maximum=" + str(tied_summits))
    print("boundary_clipped_windows=" + str(clipped_windows))
    print("qc_file=" + str(qc_out))


if __name__ == "__main__":
    main()
