#!/usr/bin/env python3
"""Select one aggregate RNA 3-prime maximum as the shared summit for each consensus event."""

import argparse
import csv
import gzip
import os
from collections import defaultdict
from pathlib import Path


def load_lengths(fai: Path) -> dict[str, int]:
    result = {}
    with fai.open() as handle:
        for line in handle:
            chrom, length, *_ = line.rstrip("\n").split("\t")
            result[chrom] = int(length)
    return result


def read_samples(path: Path, species: str) -> list[str]:
    with path.open(newline="") as handle:
        samples = [row["sample_id"] for row in csv.DictReader(handle, delimiter="\t") if row["species"] == species]
    if len(samples) < 2:
        raise ValueError(f"Need at least two samples for {species}")
    return samples


def atomic_write(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", required=True, choices=("ecoli", "bsubtilis"))
    parser.add_argument("--sample-sheet", required=True, type=Path)
    parser.add_argument("--per-sample-root", required=True, type=Path)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--fai", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    args = parser.parse_args()
    for path in (args.sample_sheet, args.events, args.fai):
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(path)
    if args.outdir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.outdir}")
    samples, lengths = read_samples(args.sample_sheet, args.species), load_lengths(args.fai)
    events, candidates = [], set()
    with args.events.open() as handle:
        for line_number, line in enumerate(handle, 1):
            chrom, start, end, event_id, support, strand = line.rstrip("\n").split("\t")
            start_i, end_i, support_i = int(start), int(end), int(support)
            if chrom not in lengths or start_i < 0 or end_i <= start_i or end_i > lengths[chrom] or strand not in {"+", "-"} or support_i < 2:
                raise ValueError(f"Invalid event row {line_number}")
            event = {"chrom": chrom, "start": start_i, "end": end_i, "event_id": event_id, "support": support_i, "strand": strand}
            events.append(event)
            candidates.update((chrom, strand, position) for position in range(start_i + 1, end_i + 1))
    if not events:
        raise ValueError("No consensus events")

    aggregate, per_sample = defaultdict(int), {sample: defaultdict(int) for sample in samples}
    for sample in samples:
        counts = args.per_sample_root / sample / "counts" / f"{sample}.rna3end.counts.tsv.gz"
        if not counts.is_file() or counts.is_symlink():
            raise FileNotFoundError(counts)
        with gzip.open(counts, "rt") as handle:
            for line_number, line in enumerate(handle, 1):
                chrom, strand, position, count = line.rstrip("\n").split("\t")
                key, value = (chrom, strand, int(position)), int(count)
                if key in candidates:
                    aggregate[key] += value
                    per_sample[sample][key] += value

    workdir = args.outdir.with_name(args.outdir.name + f".work_{os.environ.get('SLURM_JOB_ID', os.getpid())}")
    if workdir.exists():
        raise FileExistsError(f"Work directory already exists: {workdir}")
    workdir.mkdir(parents=True); (workdir / "summary").mkdir()
    metadata, bed_rows, tie_events = [], [], 0
    for event in events:
        positions = list(range(event["start"] + 1, event["end"] + 1))
        values = [aggregate[(event["chrom"], event["strand"], position)] for position in positions]
        maximum = max(values)
        center = (event["start"] + event["end"] + 1) // 2
        tied_positions = [position for position, value in zip(positions, values) if value == maximum]
        summit = min(tied_positions, key=lambda position: (abs(position - center), position))
        tie_events += len(tied_positions) > 1
        row = {**event, "shared_summit_1based": summit, "shared_summit_signal": maximum,
               "shared_summit_tie_count": len(tied_positions), "summit_nonzero_samples": 0}
        for sample in samples:
            value = per_sample[sample][(event["chrom"], event["strand"], summit)]
            row[f"summit_count_{sample}"] = value
        row["summit_nonzero_samples"] = sum(row[f"summit_count_{sample}"] > 0 for sample in samples)
        if sum(row[f"summit_count_{sample}"] for sample in samples) != maximum:
            raise RuntimeError(f"Sample reconciliation failed: {event['event_id']}")
        metadata.append(row)
        bed_rows.append([event["chrom"], summit - 1, summit, f"{event['event_id']}_shared_summit", maximum, event["strand"]])

    header = ["chrom", "start", "end", "event_id", "support", "strand", "shared_summit_1based", "shared_summit_signal", "shared_summit_tie_count", "summit_nonzero_samples"] + [f"summit_count_{sample}" for sample in samples]
    with (workdir / "shared_summit_metadata.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, delimiter="\t")
        writer.writeheader(); writer.writerows(metadata)
    with (workdir / "shared_summits_1bp.bed").open("w") as handle:
        for row in sorted(bed_rows, key=lambda item: (item[0], item[1], item[2], item[5])):
            handle.write("\t".join(map(str, row)) + "\n")
    qc = {"species": args.species, "n_formal_samples": len(samples), "input_events": len(events), "shared_summits": len(metadata), "events_with_tied_maximum": tie_events, "selection_rule": "maximum_aggregate_RNA_3prime_signal_then_closest_to_event_center_then_lower_position", "status": "PASS"}
    with (workdir / "summary" / "shared_summit_qc.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(qc), delimiter="\t"); writer.writeheader(); writer.writerow(qc)
    os.replace(workdir, args.outdir)
    print(f"status=PASS\noutdir={args.outdir}")


if __name__ == "__main__":
    main()
