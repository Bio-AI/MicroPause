#!/usr/bin/env python3

import argparse
import csv
import gzip
import statistics
from array import array
from collections import Counter
from pathlib import Path


PROJECT = Path("/data/szhao_data/03_Bacterial/species/bsubtilis")
SAMPLES = ["SRR1232437", "SRR10987372", "SRR10987373", "SRR10987374"]
CHROM = "NC_000964.3"
HALF_WINDOW = 100
WINDOW_BP = 201
FASTA = PROJECT / "ref/bsubtilis_168_NC_000964.3.fna"
COUNT_DIR = PROJECT / "signals/rna3end_counts_mapq10_v1"
EVENT_BED = (
    PROJECT
    / "results/consensus_support2_summit10_mapq10_min30_l200_d2_v1"
    / "bsubtilis_summit10.mapq10.min30.l200.d2.support_ge2.events.merged.bed"
)


def read_fasta(path):
    sequences = {}
    name = None
    chunks = []
    with path.open() as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            if text.startswith(">"):
                if name is not None:
                    sequences[name] = "".join(chunks).upper()
                name = text[1:].split()[0]
                chunks = []
            else:
                chunks.append(text)
        if name is not None:
            sequences[name] = "".join(chunks).upper()
    if CHROM not in sequences:
        raise RuntimeError(f"Chromosome {CHROM} absent from {path}")
    return sequences[CHROM]


def reverse_complement(sequence):
    table = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    return sequence.translate(table)[::-1].upper()


def strand_oriented_sequence(genome, start0, end0, strand):
    sequence = genome[start0:end0].upper()
    return reverse_complement(sequence) if strand == "-" else sequence


def gc_fraction(sequence):
    if not sequence:
        return 0.0
    return (sequence.count("G") + sequence.count("C")) / len(sequence)


def read_events(path, chrom_length):
    events = []
    seen_ids = set()
    previous = None
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 6:
                raise RuntimeError(f"Malformed event BED row {line_number}")
            chrom, start_text, end_text, event_id, support_text, strand = fields
            start0 = int(start_text)
            end0 = int(end_text)
            support = int(support_text)
            if chrom != CHROM:
                raise RuntimeError(f"Unexpected chromosome at event row {line_number}")
            if strand not in {"+", "-"}:
                raise RuntimeError(f"Unexpected strand at event row {line_number}")
            if start0 < 0 or end0 <= start0 or end0 > chrom_length:
                raise RuntimeError(f"Invalid event coordinates at row {line_number}")
            if support < 2 or support > len(SAMPLES):
                raise RuntimeError(f"Invalid event support at row {line_number}")
            if event_id in seen_ids:
                raise RuntimeError(f"Duplicate event ID: {event_id}")
            # bedtools requires chromosome/start ordering; same-start records
            # from opposite strands need not be ordered by end or strand.
            sort_key = (chrom, start0)
            if previous is not None and sort_key < previous:
                raise RuntimeError("Event BED is not sorted")
            previous = sort_key
            seen_ids.add(event_id)
            events.append(
                {
                    "chrom": chrom,
                    "start0": start0,
                    "end0": end0,
                    "event_id": event_id,
                    "support": support,
                    "strand": strand,
                }
            )
    if not events:
        raise RuntimeError("No consensus events found")
    return events


def load_aggregate_signal(chrom_length):
    signal = {
        "+": array("d", [0.0]) * (chrom_length + 1),
        "-": array("d", [0.0]) * (chrom_length + 1),
    }
    row_counts = {}
    for sample in SAMPLES:
        path = COUNT_DIR / f"{sample}.rna3end.counts.tsv.gz"
        if not path.is_file():
            raise FileNotFoundError(path)
        rows = 0
        with gzip.open(path, "rt") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip() or line.startswith("#"):
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) != 4:
                    raise RuntimeError(f"Malformed count row {sample}:{line_number}")
                chrom, strand, position_text, count_text = fields
                if chrom != CHROM or strand not in signal:
                    continue
                position = int(position_text)
                count = int(count_text)
                if position < 1 or position > chrom_length or count < 0:
                    raise RuntimeError(f"Invalid count row {sample}:{line_number}")
                signal[strand][position] += count
                rows += 1
        row_counts[sample] = rows
    return signal, row_counts


def choose_shared_summit(event, signal):
    strand = event["strand"]
    start0 = event["start0"]
    end0 = event["end0"]
    event_center_1based = (start0 + end0 + 1) // 2
    best_signal = None
    best_positions = []
    for position_1based in range(start0 + 1, end0 + 1):
        value = signal[strand][position_1based]
        if best_signal is None or value > best_signal:
            best_signal = value
            best_positions = [position_1based]
        elif value == best_signal:
            best_positions.append(position_1based)
    summit = min(best_positions, key=lambda value: (abs(value - event_center_1based), value))
    return summit, int(best_signal or 0), len(best_positions), event_center_1based


def load_per_sample_summit_counts(summit_keys, chrom_length):
    result = {}
    for sample in SAMPLES:
        path = COUNT_DIR / f"{sample}.rna3end.counts.tsv.gz"
        selected = {}
        with gzip.open(path, "rt") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip() or line.startswith("#"):
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) != 4:
                    raise RuntimeError(f"Malformed count row {sample}:{line_number}")
                chrom, strand, position_text, count_text = fields
                if chrom != CHROM or strand not in {"+", "-"}:
                    continue
                position = int(position_text)
                if position < 1 or position > chrom_length:
                    raise RuntimeError(f"Invalid count position {sample}:{line_number}")
                key = (strand, position)
                if key in summit_keys:
                    selected[key] = selected.get(key, 0) + int(count_text)
        result[sample] = selected
    return result


def write_tsv(path, rows, header):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_bed(path, rows, start_key, end_key, name_key, score_key):
    with path.open("w") as handle:
        for row in rows:
            fields = [
                row["chrom"],
                row[start_key],
                row[end_key],
                row[name_key],
                row[score_key],
                row["strand"],
            ]
            handle.write("\t".join(map(str, fields)) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=False)
    summary_dir = outdir / "summary"
    summary_dir.mkdir()

    for path in (FASTA, EVENT_BED):
        if not path.is_file():
            raise FileNotFoundError(path)

    genome = read_fasta(FASTA)
    chrom_length = len(genome)
    events = read_events(EVENT_BED, chrom_length)
    signal, signal_input_rows = load_aggregate_signal(chrom_length)

    shared_rows = []
    event_support_counts = Counter()
    strand_event_counts = Counter()
    for event in events:
        summit, summit_signal, tie_count, event_center = choose_shared_summit(event, signal)
        summit_start0 = summit - 1
        if not (event["start0"] <= summit_start0 < event["end0"]):
            raise RuntimeError(f"Shared summit escaped event: {event['event_id']}")
        shared_rows.append(
            {
                "chrom": CHROM,
                "start": summit_start0,
                "end": summit_start0 + 1,
                "name": event["event_id"] + "_shared_summit",
                "score": summit_signal,
                "strand": event["strand"],
                "event_id": event["event_id"],
                "event_start": event["start0"],
                "event_end": event["end0"],
                "event_support": event["support"],
                "event_length": event["end0"] - event["start0"],
                "event_center_1based": event_center,
                "shared_summit_1based": summit,
                "shared_summit_signal": summit_signal,
                "shared_summit_tie_count": tie_count,
            }
        )
        event_support_counts[event["support"]] += 1
        strand_event_counts[event["strand"]] += 1

    summit_keys = {(row["strand"], row["shared_summit_1based"]) for row in shared_rows}
    per_sample_counts = load_per_sample_summit_counts(summit_keys, chrom_length)

    for row in shared_rows:
        key = (row["strand"], row["shared_summit_1based"])
        sample_values = []
        for sample in SAMPLES:
            value = per_sample_counts[sample].get(key, 0)
            row[f"summit_count_{sample}"] = value
            sample_values.append(value)
        row["summit_nonzero_samples"] = sum(value > 0 for value in sample_values)
        if sum(sample_values) != row["shared_summit_signal"]:
            raise RuntimeError(f"Per-sample summit counts do not sum correctly: {row['event_id']}")

    positive_rows = []
    edge_filtered = 0
    n_filtered = 0
    for row in shared_rows:
        summit = row["shared_summit_1based"]
        start0 = summit - HALF_WINDOW - 1
        end0 = summit + HALF_WINDOW
        if start0 < 0 or end0 > chrom_length:
            edge_filtered += 1
            continue
        sequence = strand_oriented_sequence(genome, start0, end0, row["strand"])
        if len(sequence) != WINDOW_BP:
            raise RuntimeError(f"Unexpected positive window length: {row['event_id']}")
        if "N" in sequence:
            n_filtered += 1
            continue
        positive = {
            "chrom": CHROM,
            "start": start0,
            "end": end0,
            "strand": row["strand"],
            "window_id": row["event_id"] + "_shared_summit_201bp",
            "sequence": sequence,
            "y_binary": 1,
            "source": "shared_summit_positive_201bp",
            "event_id": row["event_id"],
            "event_start": row["event_start"],
            "event_end": row["event_end"],
            "event_support": row["event_support"],
            "event_length": row["event_length"],
            "event_center_1based": row["event_center_1based"],
            "shared_summit_1based": summit,
            "shared_summit_signal": row["shared_summit_signal"],
            "shared_summit_tie_count": row["shared_summit_tie_count"],
            "summit_nonzero_samples": row["summit_nonzero_samples"],
            "gc_content": gc_fraction(sequence),
        }
        for sample in SAMPLES:
            positive[f"summit_count_{sample}"] = row[f"summit_count_{sample}"]
        positive_rows.append(positive)

    if len(shared_rows) != len(events):
        raise RuntimeError("Event-to-shared-summit reconciliation failed")
    if len(positive_rows) + edge_filtered + n_filtered != len(shared_rows):
        raise RuntimeError("Shared-summit-to-positive-window reconciliation failed")

    sample_columns = [f"summit_count_{sample}" for sample in SAMPLES]
    shared_header = [
        "chrom", "start", "end", "name", "score", "strand", "event_id",
        "event_start", "event_end", "event_support", "event_length",
        "event_center_1based", "shared_summit_1based", "shared_summit_signal",
        "shared_summit_tie_count", "summit_nonzero_samples",
    ] + sample_columns
    positive_header = [
        "chrom", "start", "end", "strand", "window_id", "sequence", "y_binary",
        "source", "event_id", "event_start", "event_end", "event_support",
        "event_length", "event_center_1based", "shared_summit_1based",
        "shared_summit_signal", "shared_summit_tie_count", "summit_nonzero_samples",
    ] + sample_columns + ["gc_content"]

    write_tsv(outdir / "bsubtilis_shared_summit_metadata.tsv", shared_rows, shared_header)
    write_bed(
        outdir / "bsubtilis_shared_summits_1bp.bed",
        shared_rows,
        "start",
        "end",
        "name",
        "score",
    )
    write_tsv(outdir / "bsubtilis_shared_summit_positive201.tsv", positive_rows, positive_header)
    write_bed(
        outdir / "bsubtilis_shared_summit_positive201.bed",
        positive_rows,
        "start",
        "end",
        "window_id",
        "shared_summit_signal",
    )

    with (summary_dir / "event_support_distribution.tsv").open("w") as handle:
        handle.write("event_support\tn_events\n")
        for support in range(2, len(SAMPLES) + 1):
            handle.write(f"{support}\t{event_support_counts[support]}\n")

    nonzero_distribution = Counter(row["summit_nonzero_samples"] for row in shared_rows)
    with (summary_dir / "shared_summit_nonzero_sample_distribution.tsv").open("w") as handle:
        handle.write("nonzero_samples_at_shared_summit\tn_events\n")
        for count in range(0, len(SAMPLES) + 1):
            handle.write(f"{count}\t{nonzero_distribution[count]}\n")

    summit_signals = [row["shared_summit_signal"] for row in shared_rows]
    with (summary_dir / "shared_summit_signal_summary.tsv").open("w") as handle:
        handle.write("metric\tvalue\n")
        handle.write(f"minimum\t{min(summit_signals)}\n")
        handle.write(f"median\t{statistics.median(summit_signals)}\n")
        handle.write(f"mean\t{statistics.fmean(summit_signals):.6f}\n")
        handle.write(f"maximum\t{max(summit_signals)}\n")

    zero_signal_events = sum(row["shared_summit_signal"] == 0 for row in shared_rows)
    tied_maximum_events = sum(row["shared_summit_tie_count"] > 1 for row in shared_rows)
    positive_strands = Counter(row["strand"] for row in positive_rows)
    status = "PASS"
    qc_rows = [
        ("status", status),
        ("chromosome", CHROM),
        ("chromosome_length", chrom_length),
        ("formal_samples", ",".join(SAMPLES)),
        ("merged_consensus_events", len(events)),
        ("shared_summits", len(shared_rows)),
        ("shared_summits_plus", strand_event_counts["+"]),
        ("shared_summits_minus", strand_event_counts["-"]),
        ("zero_signal_events", zero_signal_events),
        ("events_with_tied_maximum", tied_maximum_events),
        ("positive201_after_edge_N_filter", len(positive_rows)),
        ("positive201_plus", positive_strands["+"]),
        ("positive201_minus", positive_strands["-"]),
        ("positive201_edge_filtered", edge_filtered),
        ("positive201_N_filtered", n_filtered),
        ("window_bp", WINDOW_BP),
        ("signal_input_rows_total", sum(signal_input_rows.values())),
        ("shared_summit_rule", "sum_same_strand_RNA3end_counts_across_4_samples_then_max_then_closest_to_event_center_then_lower_position"),
        ("positive_window_rule", "201bp_strand_oriented_100bp_upstream_plus_summit_plus_100bp_downstream"),
    ]
    for sample in SAMPLES:
        qc_rows.append((f"signal_input_rows_{sample}", signal_input_rows[sample]))
    with (summary_dir / "shared_summit_201bp_qc.tsv").open("w") as handle:
        handle.write("metric\tvalue\n")
        for metric, value in qc_rows:
            handle.write(f"{metric}\t{value}\n")

    print(f"status={status}")
    print(f"merged_consensus_events={len(events)}")
    print(f"shared_summits={len(shared_rows)}")
    print(f"zero_signal_events={zero_signal_events}")
    print(f"events_with_tied_maximum={tied_maximum_events}")
    print(f"positive201_after_edge_N_filter={len(positive_rows)}")
    print(f"positive201_edge_filtered={edge_filtered}")
    print(f"positive201_N_filtered={n_filtered}")
    print(f"qc={summary_dir / 'shared_summit_201bp_qc.tsv'}")


if __name__ == "__main__":
    main()
