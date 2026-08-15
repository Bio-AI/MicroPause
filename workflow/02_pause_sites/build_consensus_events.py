#!/usr/bin/env python3
"""Build strand-specific support>=2 consensus events from per-sample summit windows."""

import argparse
import csv
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Tuple


def require_file(path: Path) -> None:
    if not path.is_file() or path.is_symlink() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing, empty, or symlink input: {path}")


def read_samples(path: Path, species: str) -> list[str]:
    samples = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["species"] == species:
                samples.append(row["sample_id"])
    if len(samples) < 2:
        raise ValueError(f"Need at least two formal samples for {species}")
    return samples


def run_to_file(command: list[str], output: Path) -> None:
    with output.open("w") as handle:
        subprocess.run(command, check=True, stdout=handle)


def validate_bed(path: Path, support_max: int) -> int:
    rows = 0
    previous: Optional[Tuple[str, int, int, str]] = None
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 6:
                raise ValueError(f"Malformed BED row {line_number}: {path}")
            chrom, start, end, _, support, strand = fields
            start_i, end_i, support_i = int(start), int(end), int(support)
            if start_i < 0 or end_i <= start_i or not 2 <= support_i <= support_max or strand not in {"+", "-"}:
                raise ValueError(f"Invalid BED row {line_number}: {path}")
            key = (chrom, start_i, end_i, strand)
            if previous is not None and key < previous:
                raise ValueError(f"Unsorted BED row {line_number}: {path}")
            previous = key
            rows += 1
    if rows == 0:
        raise ValueError(f"Empty consensus output: {path}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", required=True, choices=("ecoli", "bsubtilis"))
    parser.add_argument("--sample-sheet", required=True, type=Path)
    parser.add_argument("--per-sample-root", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--support", type=int, default=2)
    args = parser.parse_args()
    if shutil.which("bedtools") is None:
        raise RuntimeError("bedtools is not available on PATH")
    if not args.sample_sheet.is_file():
        raise FileNotFoundError(args.sample_sheet)
    if args.outdir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.outdir}")
    samples = read_samples(args.sample_sheet, args.species)
    workdir = args.outdir.with_name(args.outdir.name + f".work_{os.environ.get('SLURM_JOB_ID', os.getpid())}")
    if workdir.exists():
        raise FileExistsError(f"Work directory already exists: {workdir}")
    workdir.mkdir(parents=True)
    (workdir / "summary").mkdir()

    fragment_paths = []
    for strand, label in (("+", "plus"), ("-", "minus")):
        inputs = [args.per_sample_root / sample / "summit10" / f"{sample}.{label}.bed" for sample in samples]
        for item in inputs:
            require_file(item)
        multiinter = workdir / f"{args.species}.{label}.multiinter.tsv"
        run_to_file(["bedtools", "multiinter", "-i", *map(str, inputs)], multiinter)
        fragments = workdir / f"{args.species}.{label}.support_ge{args.support}.fragments.bed"
        with multiinter.open() as source, fragments.open("w") as target:
            for line_number, line in enumerate(source, 1):
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 4:
                    raise ValueError(f"Malformed multiinter row {line_number}: {multiinter}")
                support = int(fields[3])
                if support >= args.support:
                    target.write(f"{fields[0]}\t{fields[1]}\t{fields[2]}\t{support}\t.\t{strand}\n")
        fragment_paths.append(fragments)

    combined = workdir / f"{args.species}.support_ge{args.support}.fragments.combined.bed"
    rows = []
    for path in fragment_paths:
        rows.extend(line.rstrip("\n").split("\t") for line in path.open() if line.strip())
    rows.sort(key=lambda row: (row[0], int(row[1]), int(row[2]), row[5]))
    with combined.open("w") as handle:
        for row in rows:
            handle.write("\t".join(row) + "\n")
    if not rows:
        raise ValueError("No support-qualified summit fragments")

    merged_raw = workdir / f"{args.species}.support_ge{args.support}.events.raw.tsv"
    run_to_file(["bedtools", "merge", "-s", "-i", str(combined), "-c", "4,6", "-o", "max,distinct"], merged_raw)
    event_path = workdir / f"{args.species}.support_ge{args.support}.events.merged.bed"
    with merged_raw.open() as source, event_path.open("w") as target:
        for ordinal, line in enumerate(source, 1):
            chrom, start, end, support, strand = line.rstrip("\n").split("\t")
            target.write(f"{chrom}\t{start}\t{end}\t{args.species}_consensus_event_{ordinal}\t{support}\t{strand}\n")
    event_count = validate_bed(event_path, len(samples))

    summary = [{
        "species": args.species, "n_formal_samples": len(samples), "support_threshold": args.support,
        "plus_support_fragments": sum(1 for _ in fragment_paths[0].open()),
        "minus_support_fragments": sum(1 for _ in fragment_paths[1].open()),
        "combined_support_fragments": len(rows), "merged_consensus_events": event_count,
        "merge_rule": "bedtools_merge_stranded_bookended;event_support_is_max_support_of_merged_fragments",
        "status": "PASS",
    }]
    summary_path = workdir / "summary" / "consensus_events_qc.tsv"
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]), delimiter="\t")
        writer.writeheader(); writer.writerows(summary)
    os.replace(workdir, args.outdir)
    print(f"status=PASS\noutdir={args.outdir}")


if __name__ == "__main__":
    main()
