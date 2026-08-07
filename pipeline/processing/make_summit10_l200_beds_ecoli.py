#!/usr/bin/env python3

from pathlib import Path
from collections import defaultdict
from bisect import bisect_left, bisect_right

BASE = Path("/data/szhao_data/03_Bacterial")

SAMPLES = [
    "SRR1232430",
    "SRR1603659",
    "SRR24324338",
    "SRR24324339",
    "SRR24324340",
]

HALF = 10  # summit ±10 bp, BED length = 21 bp

OUTDIR = BASE / "results/consensus_summit10_l200/per_sample_bed"
SUMMARY = BASE / "results/consensus_summit10_l200/summary/summit10_l200_per_sample_summary.tsv"

OUTDIR.mkdir(parents=True, exist_ok=True)
SUMMARY.parent.mkdir(parents=True, exist_ok=True)


def read_fasta_lengths():
    fasta_files = (
        list((BASE / "ref").glob("*.fa")) +
        list((BASE / "ref").glob("*.fasta")) +
        list((BASE / "ref").glob("*.fna"))
    )
    if not fasta_files:
        raise FileNotFoundError("No fasta file found in ref/")

    lengths = {}
    current = None
    n = 0

    with open(fasta_files[0]) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith(">"):
                if current is not None:
                    lengths[current] = n
                current = line[1:].split()[0]
                n = 0
            else:
                n += len(line.strip())
        if current is not None:
            lengths[current] = n

    return lengths


def load_signal(signal_file):
    signals = defaultdict(list)

    with open(signal_file) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue

            x = line.rstrip("\n").split()
            if len(x) < 4:
                continue

            chrom = x[0]
            strand = x[1]
            pos = int(x[2])
            count = float(x[3])

            signals[(chrom, strand)].append((pos, count))

    indexed = {}
    for key, vals in signals.items():
        vals.sort()
        positions = [v[0] for v in vals]
        counts = [v[1] for v in vals]
        indexed[key] = (positions, counts)

    return indexed


def find_summit(indexed_signal, chrom, strand, start, end):
    key = (chrom, strand)
    if key not in indexed_signal:
        return None, None

    positions, counts = indexed_signal[key]

    i = bisect_left(positions, start)
    j = bisect_right(positions, end)

    if i >= j:
        return None, None

    center = (start + end) / 2.0
    best_pos = None
    best_count = None
    best_dist = None

    for k in range(i, j):
        pos = positions[k]
        count = counts[k]
        dist = abs(pos - center)

        if best_count is None or count > best_count or (count == best_count and dist < best_dist):
            best_pos = pos
            best_count = count
            best_dist = dist

    return best_pos, best_count


def main():
    chrom_lengths = read_fasta_lengths()

    summary_rows = [[
        "sample",
        "raw_l200_clusters",
        "summit10_records",
        "plus_summit10_records",
        "minus_summit10_records",
        "missing_summit"
    ]]

    for sample in SAMPLES:
        signal_file = BASE / sample / f"{sample}.trimmed.RNAstrand.3end.paraclu_input.tsv"
        cut_file = BASE / sample / f"{sample}.trimmed.RNAstrand.3end.paraclu.cut.tsv"

        if not signal_file.exists():
            raise FileNotFoundError(signal_file)
        if not cut_file.exists():
            raise FileNotFoundError(cut_file)

        indexed_signal = load_signal(signal_file)

        plus_records = []
        minus_records = []
        raw_clusters = 0
        missing = 0

        with open(cut_file) as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue

                x = line.rstrip("\n").split()
                if len(x) < 8:
                    continue

                raw_clusters += 1

                chrom = x[0]
                strand = x[1]
                start = int(x[2])
                end = int(x[3])

                summit_pos, summit_count = find_summit(indexed_signal, chrom, strand, start, end)

                if summit_pos is None:
                    summit_pos = int(round((start + end) / 2.0))
                    summit_count = 0.0
                    missing += 1

                if chrom not in chrom_lengths:
                    raise ValueError(f"Chromosome {chrom} not found in reference fasta")

                chrom_len = chrom_lengths[chrom]

                # paraclu coordinate is 1-based; BED is 0-based half-open
                summit0 = summit_pos - 1

                bed_start = max(0, summit0 - HALF)
                bed_end = min(chrom_len, summit0 + HALF + 1)

                if bed_end <= bed_start:
                    continue

                name = f"{sample}_summit_{raw_clusters}"
                score = summit_count

                rec = [chrom, bed_start, bed_end, name, score, strand]

                if strand == "+":
                    plus_records.append(rec)
                elif strand == "-":
                    minus_records.append(rec)

        plus_records.sort(key=lambda r: (r[0], r[1], r[2]))
        minus_records.sort(key=lambda r: (r[0], r[1], r[2]))

        plus_out = OUTDIR / f"{sample}.summit10.l200.d2.plus.bed"
        minus_out = OUTDIR / f"{sample}.summit10.l200.d2.minus.bed"

        with open(plus_out, "w") as out:
            for r in plus_records:
                out.write("\t".join(map(str, r)) + "\n")

        with open(minus_out, "w") as out:
            for r in minus_records:
                out.write("\t".join(map(str, r)) + "\n")

        summary_rows.append([
            sample,
            raw_clusters,
            len(plus_records) + len(minus_records),
            len(plus_records),
            len(minus_records),
            missing
        ])

    with open(SUMMARY, "w") as out:
        for row in summary_rows:
            out.write("\t".join(map(str, row)) + "\n")


if __name__ == "__main__":
    main()
