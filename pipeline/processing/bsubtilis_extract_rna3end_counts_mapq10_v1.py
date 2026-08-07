#!/usr/bin/env python3

import csv
import gzip
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path


PROJECT = Path("/data/szhao_data/03_Bacterial/species/bsubtilis")
OUTDIR = PROJECT / "signals" / "rna3end_counts_mapq10_v1"
REF_FAI = PROJECT / "ref" / "bsubtilis_168_NC_000964.3.fna.fai"
MAPQ = 10
EXCLUDE_FLAGS = 2308  # unmapped (4) + secondary (256) + supplementary (2048)
CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")
SAMPLES = {"SRR1232437", "SRR10987372", "SRR10987373", "SRR10987374"}


def reference_lengths(path):
    lengths = {}
    with path.open() as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            lengths[fields[0]] = int(fields[1])
    return lengths


def reference_span(cigar):
    total = 0
    for number, operation in CIGAR_RE.findall(cigar):
        if operation in {"M", "D", "N", "=", "X"}:
            total += int(number)
    return total


def idxstats(bam):
    completed = subprocess.run(
        ["samtools", "idxstats", str(bam)],
        check=True,
        capture_output=True,
        text=True,
    )
    mapped = 0
    unmapped = 0
    for line in completed.stdout.splitlines():
        fields = line.split("\t")
        if len(fields) >= 4:
            mapped += int(fields[2])
            unmapped += int(fields[3])
    return mapped, unmapped


def write_qc(path, row):
    temporary = Path(str(path) + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row), delimiter="\t")
        writer.writeheader()
        writer.writerow(row)
    os.replace(temporary, path)


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in SAMPLES:
        sys.exit("Usage: bsubtilis_extract_rna3end_counts_mapq10_v1.py SAMPLE")

    sample = sys.argv[1]
    bam = PROJECT / "alignments" / "trimmed" / (sample + ".trimmed.sorted.bam")
    bai = Path(str(bam) + ".bai")
    counts_path = OUTDIR / (sample + ".rna3end.counts.tsv.gz")
    qc_path = OUTDIR / (sample + ".rna3end.mapq10.qc.tsv")

    if not bam.is_file() or not bai.is_file():
        sys.exit("Missing BAM or BAI for " + sample)
    if counts_path.exists() or qc_path.exists():
        sys.exit("Refusing to overwrite existing output for " + sample)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    ref_lengths = reference_lengths(REF_FAI)
    bam_mapped_reads, bam_unmapped_reads = idxstats(bam)
    bam_total_reads = bam_mapped_reads + bam_unmapped_reads

    counts = Counter()
    retained_reads = 0
    rna_plus_reads = 0
    rna_minus_reads = 0
    invalid_records = 0

    command = [
        "samtools",
        "view",
        "-@",
        "2",
        "-F",
        str(EXCLUDE_FLAGS),
        "-q",
        str(MAPQ),
        str(bam),
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    assert process.stdout is not None
    for line in process.stdout:
        fields = line.rstrip("\n").split("\t")
        if len(fields) < 6:
            invalid_records += 1
            continue

        flag = int(fields[1])
        chrom = fields[2]
        start_1based = int(fields[3])
        cigar = fields[5]
        span = reference_span(cigar)
        if cigar == "*" or span <= 0 or chrom not in ref_lengths:
            invalid_records += 1
            continue

        end_1based = start_1based + span - 1
        # Same RNA-strand correction used by the formal E. coli pipeline:
        # BAM reverse read -> RNA plus, RNA 3' end at aligned BAM 5' end (end).
        # BAM forward read -> RNA minus, RNA 3' end at aligned BAM 5' end (start).
        if flag & 16:
            rna_strand = "+"
            position = end_1based
            rna_plus_reads += 1
        else:
            rna_strand = "-"
            position = start_1based
            rna_minus_reads += 1

        if position < 1 or position > ref_lengths[chrom]:
            invalid_records += 1
            if rna_strand == "+":
                rna_plus_reads -= 1
            else:
                rna_minus_reads -= 1
            continue

        counts[(chrom, rna_strand, position)] += 1
        retained_reads += 1

    return_code = process.wait()
    if return_code != 0:
        sys.exit("samtools view failed for " + sample)

    counts_sum = sum(counts.values())
    if counts_sum != retained_reads or rna_plus_reads + rna_minus_reads != retained_reads:
        sys.exit("Internal count reconciliation failed for " + sample)

    temporary_counts = Path(str(counts_path) + ".tmp")
    with gzip.open(temporary_counts, "wt", compresslevel=6) as handle:
        for chrom, strand, position in sorted(counts):
            handle.write(
                "{}\t{}\t{}\t{}\n".format(
                    chrom, strand, position, counts[(chrom, strand, position)]
                )
            )
    os.replace(temporary_counts, counts_path)

    plus_positions = sum(1 for key in counts if key[1] == "+")
    minus_positions = sum(1 for key in counts if key[1] == "-")
    row = {
        "sample": sample,
        "reference": ",".join(sorted(ref_lengths)),
        "bam_total_reads_idxstats": bam_total_reads,
        "bam_mapped_reads_idxstats": bam_mapped_reads,
        "bam_unmapped_reads_idxstats": bam_unmapped_reads,
        "primary_mapped_mapq10_reads": retained_reads,
        "retained_pct_of_bam_total": "{:.4f}".format(100.0 * retained_reads / bam_total_reads),
        "retained_pct_of_bam_mapped": "{:.4f}".format(100.0 * retained_reads / bam_mapped_reads),
        "rna_plus_reads": rna_plus_reads,
        "rna_minus_reads": rna_minus_reads,
        "rna_plus_pct": "{:.4f}".format(100.0 * rna_plus_reads / retained_reads),
        "rna_minus_pct": "{:.4f}".format(100.0 * rna_minus_reads / retained_reads),
        "unique_rna3end_positions": len(counts),
        "rna_plus_unique_positions": plus_positions,
        "rna_minus_unique_positions": minus_positions,
        "counts_sum": counts_sum,
        "max_count_at_one_position": max(counts.values()) if counts else 0,
        "invalid_records": invalid_records,
        "mapq_threshold": MAPQ,
        "excluded_sam_flags": EXCLUDE_FLAGS,
        "duplicate_filter": "not_applied_same_as_formal_ecoli_counting",
        "orientation_rule": "BAM_reverse_to_RNA_plus_at_alignment_end;BAM_forward_to_RNA_minus_at_alignment_start",
        "counts_file": str(counts_path),
        "status": "PASS",
    }
    write_qc(qc_path, row)

    print("sample=" + sample)
    print("bam_total_reads=" + str(bam_total_reads))
    print("primary_mapped_mapq10_reads=" + str(retained_reads))
    print("rna_plus_reads=" + str(rna_plus_reads))
    print("rna_minus_reads=" + str(rna_minus_reads))
    print("unique_rna3end_positions=" + str(len(counts)))
    print("invalid_records=" + str(invalid_records))
    print("counts_file=" + str(counts_path))
    print("qc_file=" + str(qc_path))


if __name__ == "__main__":
    main()
