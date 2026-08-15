#!/usr/bin/env python3
"""Create complete, strand-oriented 201-bp positive windows from shared summits."""

import argparse
import csv
import os
from pathlib import Path


def read_fasta(path, contig):
    name, chunks, sequence = None, [], None
    with path.open() as handle:
        for line in handle:
            text = line.strip()
            if text.startswith(">"):
                if name == contig:
                    sequence = "".join(chunks).upper()
                    break
                name, chunks = text[1:].split()[0], []
            elif name is not None:
                chunks.append(text)
        if name == contig and sequence is None:
            sequence = "".join(chunks).upper()
    if not sequence:
        raise RuntimeError("Contig not found in FASTA: " + contig)
    return sequence


def revcomp(sequence):
    return sequence.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1].upper()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", required=True, choices=("ecoli", "bsubtilis"))
    parser.add_argument("--contig", required=True)
    parser.add_argument("--fasta", required=True, type=Path)
    parser.add_argument("--shared-summits", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    args = parser.parse_args()
    for path in (args.fasta, args.shared_summits):
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(path)
    if args.outdir.exists():
        raise FileExistsError("Refusing to overwrite existing output: " + str(args.outdir))
    workdir = args.outdir.with_name(args.outdir.name + ".work_" + os.environ.get("SLURM_JOB_ID", str(os.getpid())))
    if workdir.exists():
        raise FileExistsError("Work directory already exists: " + str(workdir))
    genome = read_fasta(args.fasta, args.contig)
    workdir.mkdir(parents=True)
    rows, edge_filtered, n_filtered = [], 0, 0
    with args.shared_summits.open(newline="") as handle:
        for line_number, source in enumerate(csv.DictReader(handle, delimiter="\t"), 2):
            if source["chrom"] != args.contig or source["strand"] not in {"+", "-"}:
                raise ValueError("Invalid summit row " + str(line_number))
            summit = int(source["shared_summit_1based"])
            start, end = summit - 101, summit + 100
            if start < 0 or end > len(genome):
                edge_filtered += 1
                continue
            sequence = genome[start:end].upper()
            if source["strand"] == "-":
                sequence = revcomp(sequence)
            if len(sequence) != 201:
                raise RuntimeError("Unexpected window length at row " + str(line_number))
            if "N" in sequence:
                n_filtered += 1
                continue
            row = dict(source)
            row.update({
                "start": start, "end": end,
                "center_1based": summit,
                "window_id": source["event_id"] + "_shared_summit_201bp",
                "sequence": sequence, "y_binary": 1,
                "source": "shared_summit_positive_201bp",
                "gc_content": (sequence.count("G") + sequence.count("C")) / 201.0,
            })
            rows.append(row)
    if not rows:
        raise RuntimeError("No complete 201-bp positive windows")
    header = ["chrom", "start", "end", "strand", "window_id", "sequence", "y_binary", "source", "center_1based", "event_id", "support", "shared_summit_1based", "shared_summit_signal", "shared_summit_tie_count", "summit_nonzero_samples", "gc_content"]
    sample_columns = sorted({key for row in rows for key in row if key.startswith("summit_count_")})
    header.extend(sample_columns)
    for row in rows:
        for key in header:
            row.setdefault(key, "")
    positive_path = workdir / (args.species + "_shared_summit_positive201.tsv")
    with positive_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, delimiter="\t")
        writer.writeheader(); writer.writerows(rows)
    with (workdir / "positive_windows_qc.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["species", "input_shared_summits", "positive_complete_201bp", "edge_filtered", "n_filtered", "status"], delimiter="\t")
        writer.writeheader(); writer.writerow({"species": args.species, "input_shared_summits": len(rows) + edge_filtered + n_filtered, "positive_complete_201bp": len(rows), "edge_filtered": edge_filtered, "n_filtered": n_filtered, "status": "PASS"})
    os.replace(workdir, args.outdir)
    print("status=PASS\noutdir=" + str(args.outdir))


if __name__ == "__main__":
    main()
