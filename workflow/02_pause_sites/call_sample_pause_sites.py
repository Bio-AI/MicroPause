#!/usr/bin/env python3
"""Call strand-aware RNA 3-prime clusters and summit +/-10-bp windows for one sample."""

import argparse
import csv
import gzip
import os
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional, Tuple


CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")
EXCLUDE_FLAGS = 2308  # unmapped + secondary + supplementary


def require_input(path: Path) -> None:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Missing or invalid input: {path}")


def load_lengths(fai: Path) -> dict[str, int]:
    lengths: dict[str, int] = {}
    with fai.open() as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 2:
                raise ValueError(f"Malformed FASTA index row {line_number}: {fai}")
            lengths[fields[0]] = int(fields[1])
    if not lengths:
        raise ValueError(f"Empty FASTA index: {fai}")
    return lengths


def reference_span(cigar: str) -> int:
    return sum(int(n) for n, op in CIGAR_RE.findall(cigar) if op in {"M", "D", "N", "=", "X"})


def atomic_tsv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def atomic_bed(path: Path, rows: list[list[object]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write("\t".join(str(value) for value in row) + "\n")
    os.replace(temporary, path)


def filter_paraclu(raw_path: Path, max_length: int, min_density: float) -> list[list[str]]:
    """Formal paraclu-cut rule used for both species in the frozen analysis."""
    clusters = []
    with raw_path.open() as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split()
            if len(fields) < 8:
                continue
            start, end, sites = int(fields[2]), int(fields[3]), int(fields[4])
            cluster = {
                "fields": fields[:8], "chrom": fields[0], "strand": fields[1],
                "start": start, "end": end, "sites": sites,
                "min_density": float(fields[6]), "max_density": float(fields[7]),
                "length": end - start,
            }
            clusters.append(cluster)
    clusters = [item for item in clusters if item["sites"] > 1 and item["length"] <= max_length]
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for item in clusters:
        grouped[(item["chrom"], item["strand"])].append(item)
    kept = []
    for group in grouped.values():
        for item in group:
            containers = [other for other in group if other["start"] <= item["start"] and other["end"] >= item["end"]]
            baseline = max(containers, key=lambda other: other["length"])["min_density"]
            if baseline > 0 and item["max_density"] / baseline >= min_density:
                kept.append(item)
    regrouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for item in kept:
        regrouped[(item["chrom"], item["strand"])].append(item)
    final = []
    for group in regrouped.values():
        for item in group:
            contained = any(
                other is not item and other["start"] <= item["start"] and other["end"] >= item["end"] and other["length"] > item["length"]
                for other in group
            )
            if not contained:
                final.append(item)
    return [item["fields"] for item in sorted(final, key=lambda item: (item["chrom"], item["strand"], item["start"], item["end"]))]


def index_signal(counts: Counter) -> dict[tuple[str, str], tuple[list[int], list[int]]]:
    by_strand: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for (chrom, strand, position), value in counts.items():
        by_strand[(chrom, strand)].append((position, value))
    indexed = {}
    for key, values in by_strand.items():
        values.sort()
        indexed[key] = ([position for position, _ in values], [value for _, value in values])
    return indexed


def choose_summit(indexed: dict, chrom: str, strand: str, start: int, end: int) -> Tuple[Optional[int], int, int]:
    import bisect
    positions, values = indexed.get((chrom, strand), ([], []))
    left, right = bisect.bisect_left(positions, start), bisect.bisect_right(positions, end)
    if left >= right:
        return None, 0, 0
    maximum = max(values[left:right])
    center = (start + end) / 2.0
    candidates = [positions[i] for i in range(left, right) if values[i] == maximum]
    return min(candidates, key=lambda value: (abs(value - center), value)), maximum, len(candidates)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--bam", required=True, type=Path)
    parser.add_argument("--fai", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--mapq", type=int, default=10)
    parser.add_argument("--min-value", type=int, default=30)
    parser.add_argument("--max-cluster-length", type=int, default=200)
    parser.add_argument("--min-density", type=float, default=2.0)
    parser.add_argument("--summit-half-window", type=int, default=10)
    args = parser.parse_args()

    require_input(args.bam)
    require_input(args.fai)
    bai = Path(str(args.bam) + ".bai")
    require_input(bai)
    if args.outdir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.outdir}")
    workdir = args.outdir.with_name(args.outdir.name + f".work_{os.environ.get('SLURM_JOB_ID', os.getpid())}")
    if workdir.exists():
        raise FileExistsError(f"Work directory already exists: {workdir}")
    for command in ("samtools", "paraclu"):
        if not shutil_which(command):
            raise RuntimeError(f"Required command not found on PATH: {command}")

    lengths = load_lengths(args.fai)
    workdir.mkdir(parents=True)
    (workdir / "counts").mkdir()
    (workdir / "paraclu").mkdir()
    (workdir / "summit10").mkdir()
    (workdir / "summary").mkdir()
    counts: Counter = Counter()
    retained = plus_reads = minus_reads = invalid = 0
    command = ["samtools", "view", "-@", "2", "-F", str(EXCLUDE_FLAGS), "-q", str(args.mapq), str(args.bam)]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    assert process.stdout is not None
    for line in process.stdout:
        fields = line.rstrip("\n").split("\t")
        if len(fields) < 6:
            invalid += 1
            continue
        flag, chrom, start, cigar = int(fields[1]), fields[2], int(fields[3]), fields[5]
        span = reference_span(cigar)
        if cigar == "*" or span <= 0 or chrom not in lengths:
            invalid += 1
            continue
        if flag & 16:
            strand, position = "+", start + span - 1
            plus_reads += 1
        else:
            strand, position = "-", start
            minus_reads += 1
        if not 1 <= position <= lengths[chrom]:
            invalid += 1
            plus_reads -= strand == "+"
            minus_reads -= strand == "-"
            continue
        counts[(chrom, strand, position)] += 1
        retained += 1
    if process.wait() != 0:
        raise RuntimeError("samtools view failed")
    if retained != sum(counts.values()) or retained != plus_reads + minus_reads:
        raise RuntimeError("RNA 3-prime count reconciliation failed")

    counts_file = workdir / "counts" / f"{args.sample}.rna3end.counts.tsv.gz"
    with gzip.open(counts_file, "wt", compresslevel=6) as handle:
        for chrom, strand, position in sorted(counts):
            handle.write(f"{chrom}\t{strand}\t{position}\t{counts[(chrom, strand, position)]}\n")
    raw_input = workdir / "paraclu" / f"{args.sample}.paraclu.input.tsv"
    with raw_input.open("w") as handle:
        for chrom, strand, position in sorted(counts):
            handle.write(f"{chrom}\t{strand}\t{position}\t{counts[(chrom, strand, position)]}\n")
    raw_file = workdir / "paraclu" / f"{args.sample}.paraclu.raw.tsv"
    with raw_file.open("w") as handle:
        subprocess.run(["paraclu", str(args.min_value), str(raw_input)], check=True, stdout=handle)
    cut_rows = filter_paraclu(raw_file, args.max_cluster_length, args.min_density)
    cut_file = workdir / "paraclu" / f"{args.sample}.paraclu.min{args.min_value}.l{args.max_cluster_length}.d{args.min_density:g}.cut.tsv"
    with cut_file.open("w") as handle:
        for row in cut_rows:
            handle.write("\t".join(row) + "\n")

    indexed = index_signal(counts)
    bed_rows = {"+": [], "-": []}
    missing = tied = clipped = 0
    for ordinal, row in enumerate(cut_rows, 1):
        chrom, strand, start, end = row[0], row[1], int(row[2]), int(row[3])
        summit, signal, ties = choose_summit(indexed, chrom, strand, start, end)
        if summit is None:
            summit, signal, missing = int(round((start + end) / 2.0)), 0, missing + 1
        tied += ties > 1
        summit0 = summit - 1
        bed_start, bed_end = max(0, summit0 - args.summit_half_window), min(lengths[chrom], summit0 + args.summit_half_window + 1)
        clipped += (bed_start != summit0 - args.summit_half_window or bed_end != summit0 + args.summit_half_window + 1)
        bed_rows[strand].append([chrom, bed_start, bed_end, f"{args.sample}_summit_{ordinal}", signal, strand])
    for strand, label in (("+", "plus"), ("-", "minus")):
        rows = sorted(bed_rows[strand], key=lambda row: (row[0], row[1], row[2], row[3]))
        atomic_bed(workdir / "summit10" / f"{args.sample}.{label}.bed", rows)

    qc = [{
        "sample": args.sample, "mapq_threshold": args.mapq, "excluded_sam_flags": EXCLUDE_FLAGS,
        "orientation_rule": "BAM_reverse_to_RNA_plus_at_alignment_end;BAM_forward_to_RNA_minus_at_alignment_start",
        "paraclu_min_value": args.min_value, "paraclu_cut_max_length": args.max_cluster_length,
        "paraclu_cut_min_density": args.min_density, "summit_half_window": args.summit_half_window,
        "retained_reads": retained, "rna_plus_reads": plus_reads, "rna_minus_reads": minus_reads,
        "unique_rna3end_positions": len(counts), "raw_paraclu_clusters": count_nonempty_rows(raw_file),
        "cut_clusters": len(cut_rows), "summit10_records": len(bed_rows["+"]) + len(bed_rows["-"]),
        "missing_summit": missing, "clusters_with_tied_maximum": tied, "boundary_clipped_windows": clipped,
        "invalid_records": invalid, "status": "PASS",
    }]
    atomic_tsv(workdir / "summary" / f"{args.sample}.qc.tsv", qc, list(qc[0]))
    os.replace(workdir, args.outdir)
    print(f"status=PASS\noutdir={args.outdir}")


def shutil_which(command: str) -> Optional[str]:
    from shutil import which
    return which(command)


def count_nonempty_rows(path: Path) -> int:
    with path.open() as handle:
        return sum(1 for line in handle if line.strip() and not line.startswith("#"))


if __name__ == "__main__":
    main()
