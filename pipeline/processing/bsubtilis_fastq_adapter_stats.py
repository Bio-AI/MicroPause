#!/usr/bin/env python3

import argparse
import gzip
from collections import Counter, defaultdict
from pathlib import Path


CANDIDATE_ADAPTERS = [
    ("larson_5prime_fixed_noN", "CCGACGATCATTGATGGTGCCTACAG"),
    ("larson_5prime_fixed_withN_removed12", "CCGACGATCATT"),
    ("illumina_truseq_rna", "AGATCGGAAGAGCACACGTCTGAACTCCA"),
    ("illumina_universal_12", "AGATCGGAAGAG"),
    ("small_rna_ra3", "TGGAATTCTCGGGTGCCAAGG"),
    ("previous_ecoli_3prime_tcg", "TCGTATGCCGTCTTCTGCTTG"),
    ("previous_ecoli_3prime_atc", "ATCGTATGCCGTCTTCTGCTTG"),
]


def pct(num, denom):
    return 0.0 if denom == 0 else 100.0 * num / denom


def write_counter(path, counter, total, columns):
    with open(path, "w") as out:
        out.write("\t".join(columns) + "\n")
        for key, count in counter.most_common():
            if isinstance(key, tuple):
                values = list(key)
            else:
                values = [key]
            out.write("\t".join(map(str, values + [count, f"{pct(count, total):.6f}"])) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", required=True)
    parser.add_argument("--fastq", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--subsample-fastq", required=True)
    parser.add_argument("--max-reads", type=int, default=2_000_000)
    parser.add_argument("--kmer", type=int, default=12)
    parser.add_argument("--basecomp-len", type=int, default=25)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    subsample_fastq = Path(args.subsample_fastq)
    subsample_fastq.parent.mkdir(parents=True, exist_ok=True)

    length_counts = Counter()
    five_kmers = Counter()
    three_kmers = Counter()
    adapter_counts = defaultdict(Counter)
    five_base_counts = defaultdict(Counter)
    three_base_counts = defaultdict(Counter)
    n_reads = 0

    k = args.kmer
    bclen = args.basecomp_len

    with gzip.open(args.fastq, "rt") as handle, gzip.open(subsample_fastq, "wt", compresslevel=4) as sample_out:
        while n_reads < args.max_reads:
            name = handle.readline()
            if not name:
                break
            seq = handle.readline()
            plus = handle.readline()
            qual = handle.readline()
            if not qual:
                break

            sample_out.write(name)
            sample_out.write(seq)
            sample_out.write(plus)
            sample_out.write(qual)

            seq = seq.strip().upper()
            n_reads += 1
            length_counts[len(seq)] += 1

            if len(seq) >= k:
                five_kmers[seq[:k]] += 1
                three_kmers[seq[-k:]] += 1

            for pos, base in enumerate(seq[:bclen], start=1):
                five_base_counts[pos][base] += 1
            tail = seq[-bclen:]
            for offset, base in enumerate(tail, start=1):
                three_base_counts[offset][base] += 1

            for name_adapter, adapter in CANDIDATE_ADAPTERS:
                adapter = adapter.upper()
                for m in (8, 12, 20, len(adapter)):
                    if m > len(adapter):
                        continue
                    probe = adapter[:m]
                    if len(seq) >= len(probe) and seq.startswith(probe):
                        adapter_counts[name_adapter][f"startswith_{m}"] += 1
                    if probe in seq:
                        adapter_counts[name_adapter][f"contains_{m}"] += 1

    with open(outdir / "summary.tsv", "w") as out:
        out.write("sample\tfastq\tsubsample_fastq\treads_sampled\tmax_reads\tkmer\tbasecomp_len\n")
        out.write(
            f"{args.sample}\t{args.fastq}\t{subsample_fastq}\t{n_reads}\t{args.max_reads}\t{k}\t{bclen}\n"
        )

    write_counter(outdir / "read_length_counts.tsv", length_counts, n_reads, ["read_length", "count", "percent"])
    write_counter(outdir / "top_5prime_12mers.tsv", five_kmers, n_reads, ["kmer", "count", "percent"])
    write_counter(outdir / "top_3prime_12mers.tsv", three_kmers, n_reads, ["kmer", "count", "percent"])

    with open(outdir / "candidate_adapter_enrichment.tsv", "w") as out:
        out.write("sample\tadapter\tmetric\tcount\tpercent\n")
        for adapter_name, counts in sorted(adapter_counts.items()):
            for metric, count in counts.most_common():
                out.write(f"{args.sample}\t{adapter_name}\t{metric}\t{count}\t{pct(count, n_reads):.6f}\n")

    with open(outdir / "base_composition_5prime.tsv", "w") as out:
        out.write("sample\tposition_from_5prime\tbase\tcount\tpercent\n")
        for pos in range(1, bclen + 1):
            total = sum(five_base_counts[pos].values())
            for base in ("A", "C", "G", "T", "N"):
                count = five_base_counts[pos][base]
                out.write(f"{args.sample}\t{pos}\t{base}\t{count}\t{pct(count, total):.6f}\n")

    with open(outdir / "base_composition_3prime.tsv", "w") as out:
        out.write("sample\tposition_within_last_bases\tbase\tcount\tpercent\n")
        for pos in range(1, bclen + 1):
            total = sum(three_base_counts[pos].values())
            for base in ("A", "C", "G", "T", "N"):
                count = three_base_counts[pos][base]
                out.write(f"{args.sample}\t{pos}\t{base}\t{count}\t{pct(count, total):.6f}\n")

    print(f"sample={args.sample}")
    print(f"reads_sampled={n_reads}")
    print(f"subsample_fastq={subsample_fastq}")
    print(f"outdir={outdir}")


if __name__ == "__main__":
    main()
