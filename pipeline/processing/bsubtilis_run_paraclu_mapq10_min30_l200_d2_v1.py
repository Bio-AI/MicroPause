#!/usr/bin/env python3

import csv
import gzip
import os
import subprocess
import sys
from pathlib import Path


PROJECT = Path("/data/szhao_data/03_Bacterial/species/bsubtilis")
COUNT_DIR = PROJECT / "signals" / "rna3end_counts_mapq10_v1"
OUTDIR = PROJECT / "results" / "paraclu_mapq10_min30_l200_d2_v1"
COMMON_CUT = Path("/data/szhao_data/03_Bacterial/scripts/paraclu_cut_manual.py")
SAMPLES = {"SRR1232437", "SRR10987372", "SRR10987373", "SRR10987374"}
MIN_VALUE = 30
MAX_LEN = 200
MIN_DENSITY = 2


def atomic_tsv(path, row):
    temporary = Path(str(path) + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row), delimiter="\t")
        writer.writeheader()
        writer.writerow(row)
    os.replace(temporary, path)


def count_nonempty_lines(path):
    count = 0
    with path.open() as handle:
        for line in handle:
            if line.strip() and not line.startswith("#"):
                count += 1
    return count


def inspect_cut(path):
    total = 0
    plus = 0
    minus = 0
    min_length = None
    max_length = None
    with path.open() as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 8:
                raise RuntimeError("Malformed paraclu-cut row: " + line.rstrip("\n"))
            start = int(fields[2])
            end = int(fields[3])
            length = end - start
            if length > MAX_LEN:
                raise RuntimeError("Paraclu-cut cluster exceeds max length")
            total += 1
            if fields[1] == "+":
                plus += 1
            elif fields[1] == "-":
                minus += 1
            else:
                raise RuntimeError("Unexpected strand in paraclu-cut output")
            min_length = length if min_length is None else min(min_length, length)
            max_length = length if max_length is None else max(max_length, length)
    return total, plus, minus, min_length or 0, max_length or 0


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in SAMPLES:
        sys.exit("Usage: bsubtilis_run_paraclu_mapq10_min30_l200_d2_v1.py SAMPLE")

    sample = sys.argv[1]
    source = COUNT_DIR / (sample + ".rna3end.counts.tsv.gz")
    prefix = sample + ".rna3end.mapq10.paraclu.min30.l200.d2"
    cut_path = OUTDIR / (prefix + ".cut.tsv")
    summary_path = OUTDIR / (prefix + ".summary.tsv")
    top_path = OUTDIR / (prefix + ".top_position.tsv")

    if not source.is_file():
        sys.exit("Missing counts input: " + str(source))
    if not COMMON_CUT.is_file():
        sys.exit("Missing formal E. coli paraclu-cut implementation: " + str(COMMON_CUT))
    for path in (cut_path, summary_path, top_path):
        if path.exists():
            sys.exit("Refusing to overwrite existing output: " + str(path))

    OUTDIR.mkdir(parents=True, exist_ok=True)
    token = ".{}.{}.{}".format(sample, os.getpid(), os.environ.get("SLURM_JOB_ID", "local"))
    input_tmp = OUTDIR / (token + ".paraclu_input.tmp.tsv")
    raw_tmp = OUTDIR / (token + ".paraclu_raw.tmp.tsv")
    cut_tmp = OUTDIR / (token + ".paraclu_cut.tmp.tsv")

    input_positions = 0
    input_total_reads = 0
    top_chrom = ""
    top_strand = ""
    top_position = 0
    top_count = -1
    previous_key = None

    try:
        with gzip.open(source, "rt") as source_handle, input_tmp.open("w") as output_handle:
            for line in source_handle:
                if not line.strip():
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) != 4:
                    raise RuntimeError("Malformed count row: " + line.rstrip("\n"))
                chrom, strand, position_text, count_text = fields
                position = int(position_text)
                count = int(count_text)
                if strand not in {"+", "-"} or position < 1 or count < 1:
                    raise RuntimeError("Invalid count row: " + line.rstrip("\n"))
                key = (chrom, strand, position)
                if previous_key is not None and key < previous_key:
                    raise RuntimeError("Counts input is not sorted")
                previous_key = key
                output_handle.write(line)
                input_positions += 1
                input_total_reads += count
                if count > top_count:
                    top_chrom = chrom
                    top_strand = strand
                    top_position = position
                    top_count = count

        if input_positions == 0:
            raise RuntimeError("Counts input is empty")

        with raw_tmp.open("w") as raw_handle:
            subprocess.run(
                ["paraclu", str(MIN_VALUE), str(input_tmp)],
                check=True,
                stdout=raw_handle,
            )
        raw_clusters = count_nonempty_lines(raw_tmp)

        with cut_tmp.open("w") as cut_handle:
            subprocess.run(
                [
                    sys.executable,
                    str(COMMON_CUT),
                    "-l",
                    str(MAX_LEN),
                    "-d",
                    str(MIN_DENSITY),
                    str(raw_tmp),
                ],
                check=True,
                stdout=cut_handle,
            )

        cut_clusters, plus_clusters, minus_clusters, min_cut_len, max_cut_len = inspect_cut(cut_tmp)
        os.replace(cut_tmp, cut_path)

        top_row = {
            "sample": sample,
            "chrom": top_chrom,
            "rna_strand": top_strand,
            "position_1based": top_position,
            "count": top_count,
            "count_fraction_pct": "{:.6f}".format(100.0 * top_count / input_total_reads),
        }
        atomic_tsv(top_path, top_row)

        summary_row = {
            "sample": sample,
            "counts_source": str(source),
            "mapq_threshold": 10,
            "paraclu_min_value": MIN_VALUE,
            "paraclu_cut_max_len": MAX_LEN,
            "paraclu_cut_min_density": MIN_DENSITY,
            "input_unique_positions": input_positions,
            "input_total_reads": input_total_reads,
            "top_chrom": top_chrom,
            "top_rna_strand": top_strand,
            "top_position_1based": top_position,
            "top_count": top_count,
            "top_count_fraction_pct": "{:.6f}".format(100.0 * top_count / input_total_reads),
            "raw_paraclu_clusters": raw_clusters,
            "l200_d2_cut_clusters": cut_clusters,
            "plus_cut_clusters": plus_clusters,
            "minus_cut_clusters": minus_clusters,
            "min_cut_cluster_length": min_cut_len,
            "max_cut_cluster_length": max_cut_len,
            "cut_file": str(cut_path),
            "status": "PASS",
        }
        atomic_tsv(summary_path, summary_row)

        print("sample=" + sample)
        print("input_unique_positions=" + str(input_positions))
        print("input_total_reads=" + str(input_total_reads))
        print("top_position={}:{}:{} count={}".format(top_chrom, top_strand, top_position, top_count))
        print("raw_paraclu_clusters=" + str(raw_clusters))
        print("l200_d2_cut_clusters=" + str(cut_clusters))
        print("cut_file=" + str(cut_path))
        print("summary_file=" + str(summary_path))
    finally:
        for temporary in (input_tmp, raw_tmp, cut_tmp):
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


if __name__ == "__main__":
    main()
