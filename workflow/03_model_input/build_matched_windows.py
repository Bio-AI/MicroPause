#!/usr/bin/env python3

import argparse
import bisect
import csv
import gzip
import math
import random
from array import array
from collections import Counter, defaultdict
from pathlib import Path


SAMPLES = []
CHROM = ""
WINDOW_BP = 201
HALF = 100
SEED = 42
GRID_STEP = 5
BG_BIN_WIDTH = 0.25
MAX_BG_RADIUS = 48
BG_WEIGHT = 3.0
REL_WEIGHT = 1.0
GC_WEIGHT = 1.0
DIST_WEIGHT = 0.5

FASTA = None
GFF = None
PER_SAMPLE_ROOT = None
EVENT_BED = None
POSITIVE_INPUT = None


def parse_attrs(text):
    attributes = {}
    for item in text.split(";"):
        if not item or "=" not in item:
            continue
        key, value = item.split("=", 1)
        attributes[key] = value
    return attributes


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
    return (sequence.count("G") + sequence.count("C")) / len(sequence) if sequence else 0.0


def read_genes(path):
    genes_by_strand = {"+": [], "-": []}
    with path.open() as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9:
                continue
            chrom, _, feature_type, start, end, _, strand, _, attrs_text = fields
            if chrom != CHROM or feature_type != "gene" or strand not in genes_by_strand:
                continue
            attrs = parse_attrs(attrs_text)
            start1 = int(start)
            end1 = int(end)
            genes_by_strand[strand].append(
                {
                    "chrom": chrom,
                    "start1": start1,
                    "end1": end1,
                    "start0": start1 - 1,
                    "end0": end1,
                    "strand": strand,
                    "gene_id": attrs.get("ID", ""),
                    "gene_name": attrs.get("gene", attrs.get("Name", "")),
                    "locus_tag": attrs.get("locus_tag", ""),
                    "gene_biotype": attrs.get("gene_biotype", ""),
                    "length": end1 - start1 + 1,
                }
            )
    for strand in genes_by_strand:
        genes_by_strand[strand].sort(key=lambda gene: (gene["start0"], gene["end0"]))
    if not genes_by_strand["+"] or not genes_by_strand["-"]:
        raise RuntimeError("GFF gene parsing returned an empty strand")
    return genes_by_strand


def gene_indexes(genes_by_strand):
    return {
        strand: [gene["start0"] for gene in genes]
        for strand, genes in genes_by_strand.items()
    }


def find_gene(position_1based, strand, genes_by_strand, starts_by_strand):
    genes = genes_by_strand[strand]
    starts = starts_by_strand[strand]
    position0 = position_1based - 1
    index = bisect.bisect_right(starts, position0)
    best = None
    best_length = None
    cursor = index - 1
    while cursor >= 0 and genes[cursor]["start0"] <= position0:
        gene = genes[cursor]
        if gene["end0"] > position0:
            gene_length = gene["length"]
            if best is None or gene_length < best_length:
                best = gene
                best_length = gene_length
        if best is not None and genes[cursor]["end0"] <= position0:
            break
        cursor -= 1
        if index - cursor > 20:
            break
    return best


def gene_relative_position(position_1based, gene):
    if gene is None:
        return ""
    if gene["length"] <= 1:
        return 0.0
    if gene["strand"] == "+":
        return (position_1based - gene["start1"]) / (gene["length"] - 1)
    return (gene["end1"] - position_1based) / (gene["length"] - 1)


def all_gene_index(genes_by_strand):
    genes = genes_by_strand["+"] + genes_by_strand["-"]
    genes.sort(key=lambda gene: (gene["start0"], gene["end0"]))
    return genes, [gene["start0"] for gene in genes]


def distance_to_gene(position0, gene):
    if gene["start0"] <= position0 < gene["end0"]:
        return 0
    if position0 < gene["start0"]:
        return gene["start0"] - position0
    return position0 - (gene["end0"] - 1)


def nearest_gene_distance(position_1based, all_genes, all_starts):
    position0 = position_1based - 1
    index = bisect.bisect_left(all_starts, position0)
    best = None
    for cursor in range(max(0, index - 20), min(len(all_genes), index + 21)):
        distance = distance_to_gene(position0, all_genes[cursor])
        if best is None or distance < best:
            best = distance
            if best == 0:
                break
    return best if best is not None else ""


def opposite_strand(strand):
    return "-" if strand == "+" else "+"


def classify_context(position_1based, strand, genes_by_strand, starts_by_strand, all_genes, all_starts):
    same_gene = find_gene(position_1based, strand, genes_by_strand, starts_by_strand)
    if same_gene is not None:
        return {
            "genomic_context": "gene_body",
            "context_gene": same_gene,
            "context_rel_pos": gene_relative_position(position_1based, same_gene),
            "nearest_gene_distance": 0,
        }
    antisense_gene = find_gene(
        position_1based,
        opposite_strand(strand),
        genes_by_strand,
        starts_by_strand,
    )
    if antisense_gene is not None:
        return {
            "genomic_context": "antisense_gene_body",
            "context_gene": antisense_gene,
            "context_rel_pos": gene_relative_position(position_1based, antisense_gene),
            "nearest_gene_distance": 0,
        }
    return {
        "genomic_context": "intergenic_unannotated",
        "context_gene": None,
        "context_rel_pos": "",
        "nearest_gene_distance": nearest_gene_distance(position_1based, all_genes, all_starts),
    }


def annotate_gene_fields(row, position_1based, gene):
    row["center_1based"] = position_1based
    if gene is None:
        row.update(
            {
                "gene_id": "",
                "gene_name": "",
                "locus_tag": "",
                "gene_biotype": "",
                "gene_start": "",
                "gene_end": "",
                "gene_strand": "",
                "gene_rel_pos": "",
            }
        )
    else:
        row.update(
            {
                "gene_id": gene["gene_id"],
                "gene_name": gene["gene_name"],
                "locus_tag": gene["locus_tag"],
                "gene_biotype": gene["gene_biotype"],
                "gene_start": gene["start1"],
                "gene_end": gene["end1"],
                "gene_strand": gene["strand"],
                "gene_rel_pos": gene_relative_position(position_1based, gene),
            }
        )


def annotate_context_fields(row, context):
    gene = context["context_gene"]
    row["genomic_context"] = context["genomic_context"]
    row["context_rel_pos"] = context["context_rel_pos"]
    row["nearest_gene_distance"] = context["nearest_gene_distance"]
    if gene is None:
        row.update(
            {
                "context_gene_id": "",
                "context_gene_name": "",
                "context_locus_tag": "",
                "context_gene_strand": "",
                "context_gene_start": "",
                "context_gene_end": "",
            }
        )
    else:
        row.update(
            {
                "context_gene_id": gene["gene_id"],
                "context_gene_name": gene["gene_name"],
                "context_locus_tag": gene["locus_tag"],
                "context_gene_strand": gene["strand"],
                "context_gene_start": gene["start1"],
                "context_gene_end": gene["end1"],
            }
        )


def add_interval(mask, start0, end0):
    start0 = max(0, int(start0))
    end0 = min(len(mask), int(end0))
    if end0 > start0:
        mask[start0:end0] = b"\x01" * (end0 - start0)


def mark_bed(mask_by_strand, path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 6:
                raise RuntimeError(f"Malformed BED row {path}:{line_number}")
            chrom, start_text, end_text, _, _, strand = fields[:6]
            if chrom == CHROM and strand in mask_by_strand:
                add_interval(mask_by_strand[strand], int(start_text), int(end_text))


def mark_l200_clusters(mask_by_strand, path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 4:
                raise RuntimeError(f"Malformed l200 row {path}:{line_number}")
            chrom, strand, start_text, end_text = fields[:4]
            if chrom == CHROM and strand in mask_by_strand:
                add_interval(mask_by_strand[strand], int(start_text) - 1, int(end_text))


def build_basic_forbidden_masks(chrom_length):
    masks = {"+": bytearray(chrom_length), "-": bytearray(chrom_length)}
    for sample in SAMPLES:
        cut = PER_SAMPLE_ROOT / sample / "paraclu" / f"{sample}.paraclu.min30.l200.d2.cut.tsv"
        mark_l200_clusters(masks, cut)
        for strand_name in ("plus", "minus"):
            summit_bed = PER_SAMPLE_ROOT / sample / "summit10" / f"{sample}.{strand_name}.bed"
            mark_bed(masks, summit_bed)
    mark_bed(masks, EVENT_BED)
    return masks


def make_mask_prefix(mask):
    prefix = array("I", [0]) * (len(mask) + 1)
    total = 0
    for index, value in enumerate(mask):
        total += value
        prefix[index + 1] = total
    return prefix


def interval_clean(prefix, start0, end0):
    if start0 < 0 or end0 > len(prefix) - 1:
        return False
    return prefix[end0] - prefix[start0] == 0


def load_signal_arrays(chrom_length):
    signal = {
        "+": array("d", [0.0]) * (chrom_length + 1),
        "-": array("d", [0.0]) * (chrom_length + 1),
    }
    row_counts = {}
    for sample in SAMPLES:
        path = PER_SAMPLE_ROOT / sample / "counts" / f"{sample}.rna3end.counts.tsv.gz"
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


def make_signal_prefix(signal_array, forbidden_mask):
    prefix = array("d", [0.0]) * len(signal_array)
    total = 0.0
    for position in range(1, len(signal_array)):
        if forbidden_mask[position - 1] == 0:
            total += signal_array[position]
        prefix[position] = total
    return prefix


def signal_sum(prefix, start0, end0):
    start0 = max(0, start0)
    end0 = min(len(prefix) - 1, end0)
    if end0 <= start0:
        return 0.0
    return prefix[end0] - prefix[start0]


def read_positive_rows(path, genome, genes_by_strand, starts_by_strand, all_genes, all_starts, signal_bg_prefix):
    rows = []
    seen_ids = set()
    with path.open() as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for line_number, source_row in enumerate(reader, 2):
            row = dict(source_row)
            if row["chrom"] != CHROM or row["strand"] not in {"+", "-"}:
                raise RuntimeError(f"Invalid positive row {line_number}")
            start0 = int(row["start"])
            end0 = int(row["end"])
            position_1based = int(row["shared_summit_1based"])
            if end0 - start0 != WINDOW_BP or len(row["sequence"]) != WINDOW_BP or "N" in row["sequence"]:
                raise RuntimeError(f"Invalid positive window {line_number}")
            expected = strand_oriented_sequence(genome, start0, end0, row["strand"])
            if expected != row["sequence"]:
                raise RuntimeError(f"Positive sequence mismatch {line_number}")
            if row["window_id"] in seen_ids:
                raise RuntimeError(f"Duplicate positive ID: {row['window_id']}")
            seen_ids.add(row["window_id"])
            gene = find_gene(position_1based, row["strand"], genes_by_strand, starts_by_strand)
            context = classify_context(
                position_1based,
                row["strand"],
                genes_by_strand,
                starts_by_strand,
                all_genes,
                all_starts,
            )
            annotate_gene_fields(row, position_1based, gene)
            annotate_context_fields(row, context)
            calculated_gc = gc_fraction(row["sequence"])
            if abs(calculated_gc - float(row["gc_content"])) > 1e-12:
                raise RuntimeError(f"Positive GC mismatch {line_number}")
            row["gc_content"] = calculated_gc
            row["local_bg_signal"] = signal_sum(signal_bg_prefix[row["strand"]], start0, end0)
            row["matched_positive_id"] = ""
            row["match_source"] = ""
            row["match_score"] = ""
            row["y_binary"] = 1
            rows.append(row)
    if not rows:
        raise RuntimeError("No positive rows loaded")
    return rows


def background_bin(value):
    return int(round(math.log1p(max(0.0, float(value))) / BG_BIN_WIDTH))


def build_candidates(genome, genes_by_strand, starts_by_strand, all_genes, all_starts, negative_prefix, signal_bg_prefix):
    candidates_by_context_bg = defaultdict(list)
    context_counts = Counter()
    total = 0
    for strand in ("+", "-"):
        for position_1based in range(HALF + 1, len(genome) - HALF + 1, GRID_STEP):
            start0 = position_1based - HALF - 1
            end0 = position_1based + HALF
            if not interval_clean(negative_prefix[strand], start0, end0):
                continue
            sequence = strand_oriented_sequence(genome, start0, end0, strand)
            if len(sequence) != WINDOW_BP or "N" in sequence:
                continue
            background = signal_sum(signal_bg_prefix[strand], start0, end0)
            if background <= 0:
                continue
            context = classify_context(
                position_1based,
                strand,
                genes_by_strand,
                starts_by_strand,
                all_genes,
                all_starts,
            )
            gc = gc_fraction(sequence)
            bg_bin = background_bin(background)
            candidate = (
                position_1based,
                start0,
                end0,
                strand,
                context["genomic_context"],
                context["context_gene"]["gene_id"] if context["context_gene"] is not None else "",
                gc,
                background,
                context["context_rel_pos"],
                context["nearest_gene_distance"],
                bg_bin,
            )
            candidates_by_context_bg[(context["genomic_context"], strand, bg_bin)].append(candidate)
            context_counts[context["genomic_context"]] += 1
            total += 1
    for candidates in candidates_by_context_bg.values():
        random.shuffle(candidates)
    return candidates_by_context_bg, context_counts, total


def candidate_score(positive, candidate):
    _, _, _, _, context_name, _, gc, background, relative_position, distance, _ = candidate
    score = (
        BG_WEIGHT * abs(math.log1p(background) - math.log1p(float(positive["local_bg_signal"])))
        + GC_WEIGHT * (abs(gc - float(positive["gc_content"])) / 0.02)
    )
    if context_name in {"gene_body", "antisense_gene_body"}:
        score += REL_WEIGHT * (
            abs(float(relative_position) - float(positive["context_rel_pos"])) / 0.10
        )
    else:
        score += DIST_WEIGHT * abs(
            math.log1p(float(distance)) - math.log1p(float(positive["nearest_gene_distance"]))
        )
    return score


def select_negative_for_positive(positive, candidates_by_context_bg, used):
    strand = positive["strand"]
    context_name = positive["genomic_context"]
    gc = float(positive["gc_content"])
    relative_position = (
        float(positive["context_rel_pos"]) if positive["context_rel_pos"] != "" else None
    )
    distance = (
        float(positive["nearest_gene_distance"])
        if positive["nearest_gene_distance"] != ""
        else None
    )
    positive_bg_bin = background_bin(positive["local_bg_signal"])
    for radius in range(MAX_BG_RADIUS + 1):
        bins = [positive_bg_bin] if radius == 0 else [positive_bg_bin - radius, positive_bg_bin + radius]
        best = []
        for bg_bin in bins:
            for candidate in candidates_by_context_bg.get((context_name, strand, bg_bin), []):
                key = (candidate[3], candidate[0])
                if key in used:
                    continue
                gc_difference = abs(candidate[6] - gc)
                if context_name in {"gene_body", "antisense_gene_body"}:
                    relative_difference = abs(float(candidate[8]) - relative_position)
                    if radius <= 4 and (relative_difference > 0.20 or gc_difference > 0.10):
                        continue
                    if radius <= 12 and (relative_difference > 0.35 or gc_difference > 0.15):
                        continue
                else:
                    distance_difference = abs(
                        math.log1p(float(candidate[9])) - math.log1p(distance)
                    )
                    if radius <= 4 and (distance_difference > 2.0 or gc_difference > 0.10):
                        continue
                    if radius <= 12 and (distance_difference > 4.0 or gc_difference > 0.15):
                        continue
                best.append((candidate_score(positive, candidate), candidate))
        if best:
            best.sort(key=lambda item: item[0])
            _, chosen = best[0]
            used.add((chosen[3], chosen[0]))
            return chosen, f"{context_name}_same_strand_bg_radius_{radius}"
    return None, "unmatched_no_candidate"


def describe(values):
    clean = [float(value) for value in values if value != "" and value is not None]
    if not clean:
        return {key: "" for key in ("n", "mean", "sd", "min", "p25", "median", "p75", "max")}
    clean.sort()
    count = len(clean)
    mean = sum(clean) / count
    sd = math.sqrt(sum((value - mean) ** 2 for value in clean) / (count - 1)) if count > 1 else 0.0

    def quantile(fraction):
        if count == 1:
            return clean[0]
        position = fraction * (count - 1)
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return clean[lower]
        return clean[lower] * (upper - position) + clean[upper] * (position - lower)

    return {
        "n": count,
        "mean": mean,
        "sd": sd,
        "min": clean[0],
        "p25": quantile(0.25),
        "median": quantile(0.50),
        "p75": quantile(0.75),
        "max": clean[-1],
    }


def ks_statistic(first, second):
    first = sorted(float(value) for value in first if value != "")
    second = sorted(float(value) for value in second if value != "")
    if not first or not second:
        return ""
    i = j = 0
    maximum = 0.0
    while i < len(first) and j < len(second):
        value = min(first[i], second[j])
        while i < len(first) and first[i] <= value:
            i += 1
        while j < len(second) and second[j] <= value:
            j += 1
        maximum = max(maximum, abs(i / len(first) - j / len(second)))
    return maximum


def write_tsv(path, rows, header):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_bed(path, rows):
    with path.open("w") as handle:
        for row in rows:
            score = row["match_score"] if row["match_score"] != "" else 0
            handle.write(
                "\t".join(
                    map(
                        str,
                        [row["chrom"], row["start"], row["end"], row["window_id"], score, row["strand"]],
                    )
                )
                + "\n"
            )


def count_overlaps(rows, prefix_by_strand):
    return sum(
        not interval_clean(prefix_by_strand[row["strand"]], int(row["start"]), int(row["end"]))
        for row in rows
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--species", required=True, choices=("ecoli", "bsubtilis"))
    parser.add_argument("--samples", required=True, help="Comma-separated formal sample IDs")
    parser.add_argument("--contig", required=True)
    parser.add_argument("--fasta", required=True, type=Path)
    parser.add_argument("--gff", required=True, type=Path)
    parser.add_argument("--per-sample-root", required=True, type=Path)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--positive-input", required=True, type=Path)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()
    global SAMPLES, CHROM, FASTA, GFF, PER_SAMPLE_ROOT, EVENT_BED, POSITIVE_INPUT
    SAMPLES = [sample for sample in args.samples.split(",") if sample]
    CHROM = args.contig
    FASTA, GFF = args.fasta, args.gff
    PER_SAMPLE_ROOT, EVENT_BED, POSITIVE_INPUT = args.per_sample_root, args.events, args.positive_input
    if len(SAMPLES) < 2 or len(SAMPLES) != len(set(SAMPLES)):
        raise RuntimeError("Need at least two unique formal samples")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=False)
    summary_dir = outdir / "summary"
    summary_dir.mkdir()

    for path in (FASTA, GFF, EVENT_BED, POSITIVE_INPUT):
        if not path.is_file():
            raise FileNotFoundError(path)

    random.seed(SEED)
    genome = read_fasta(FASTA)
    chrom_length = len(genome)
    genes_by_strand = read_genes(GFF)
    starts_by_strand = gene_indexes(genes_by_strand)
    all_genes, all_starts = all_gene_index(genes_by_strand)
    signal, signal_rows = load_signal_arrays(chrom_length)

    basic_mask = build_basic_forbidden_masks(chrom_length)
    basic_prefix = {strand: make_mask_prefix(basic_mask[strand]) for strand in ("+", "-")}
    signal_bg_prefix = {
        strand: make_signal_prefix(signal[strand], basic_mask[strand])
        for strand in ("+", "-")
    }

    positive_rows = read_positive_rows(
        POSITIVE_INPUT,
        genome,
        genes_by_strand,
        starts_by_strand,
        all_genes,
        all_starts,
        signal_bg_prefix,
    )

    negative_mask = {strand: bytearray(basic_mask[strand]) for strand in ("+", "-")}
    for row in positive_rows:
        add_interval(negative_mask[row["strand"]], row["start"], row["end"])
    negative_prefix = {
        strand: make_mask_prefix(negative_mask[strand]) for strand in ("+", "-")
    }

    candidates_by_context_bg, candidate_context_counts, total_candidates = build_candidates(
        genome,
        genes_by_strand,
        starts_by_strand,
        all_genes,
        all_starts,
        negative_prefix,
        signal_bg_prefix,
    )

    used = set()
    matched_positive_rows = []
    negative_rows = []
    unmatched_reasons = Counter()
    matchable = list(positive_rows)
    matchable.sort(
        key=lambda row: (row["genomic_context"], background_bin(row["local_bg_signal"])),
        reverse=True,
    )

    sample_count_columns = [f"summit_count_{sample}" for sample in SAMPLES]
    for positive in matchable:
        candidate, match_source = select_negative_for_positive(
            positive, candidates_by_context_bg, used
        )
        if candidate is None:
            unmatched_reasons[match_source] += 1
            continue
        positive = dict(positive)
        positive["match_source"] = match_source
        positive["matched_positive_id"] = positive["window_id"]
        (
            negative_center,
            start0,
            end0,
            strand,
            _,
            _,
            gc,
            background,
            _,
            _,
            _,
        ) = candidate
        sequence = strand_oriented_sequence(genome, start0, end0, strand)
        gene = find_gene(negative_center, strand, genes_by_strand, starts_by_strand)
        context = classify_context(
            negative_center,
            strand,
            genes_by_strand,
            starts_by_strand,
            all_genes,
            all_starts,
        )
        score = candidate_score(positive, candidate)
        negative = {
            "chrom": CHROM,
            "start": start0,
            "end": end0,
            "strand": strand,
            "window_id": "negative_for_" + positive["window_id"],
            "sequence": sequence,
            "y_binary": 0,
            "source": "stratified_bgmatched_negative_201bp",
            "event_id": "",
            "event_start": "",
            "event_end": "",
            "event_support": "",
            "event_length": "",
            "event_center_1based": "",
            "shared_summit_1based": "",
            "shared_summit_signal": "",
            "shared_summit_tie_count": "",
            "summit_nonzero_samples": "",
            "gc_content": gc,
            "local_bg_signal": background,
            "matched_positive_id": positive["window_id"],
            "match_source": match_source,
            "match_score": score,
        }
        for column in sample_count_columns:
            negative[column] = ""
        annotate_gene_fields(negative, negative_center, gene)
        annotate_context_fields(negative, context)
        positive["match_score"] = score
        matched_positive_rows.append(positive)
        negative_rows.append(negative)

    main_header = [
        "chrom", "start", "end", "strand", "window_id", "sequence", "y_binary", "source",
        "center_1based", "event_id", "event_start", "event_end", "event_support", "event_length",
        "event_center_1based", "shared_summit_1based", "shared_summit_signal",
        "shared_summit_tie_count", "summit_nonzero_samples",
    ] + sample_count_columns + [
        "gene_id", "gene_name", "locus_tag", "gene_biotype", "gene_start", "gene_end",
        "gene_strand", "gene_rel_pos", "genomic_context", "context_gene_id",
        "context_gene_name", "context_locus_tag", "context_gene_strand", "context_gene_start",
        "context_gene_end", "context_rel_pos", "nearest_gene_distance", "gc_content",
        "local_bg_signal", "matched_positive_id", "match_source", "match_score",
    ]

    combined_rows = matched_positive_rows + negative_rows
    combined_rows.sort(
        key=lambda row: (int(row["y_binary"]), row["strand"], int(row["start"]), row["window_id"])
    )
    write_tsv(outdir / (args.species + "_shared_summit_positive201_all_annotated.tsv"), positive_rows, main_header)
    write_tsv(outdir / (args.species + "_shared_summit_positive201_matched.tsv"), matched_positive_rows, main_header)
    write_tsv(outdir / (args.species + "_shared_summit_negative201_matched.tsv"), negative_rows, main_header)
    write_tsv(outdir / (args.species + "_shared_summit_posneg201_matched.tsv"), combined_rows, main_header)
    write_bed(outdir / (args.species + "_shared_summit_positive201_matched.bed"), matched_positive_rows)
    write_bed(outdir / (args.species + "_shared_summit_negative201_matched.bed"), negative_rows)

    strand_rows = []
    for label, rows in (
        ("positive_all", positive_rows),
        ("positive_matched", matched_positive_rows),
        ("negative_matched", negative_rows),
    ):
        counts = Counter(row["strand"] for row in rows)
        for strand in ("+", "-"):
            strand_rows.append({"set": label, "strand": strand, "count": counts[strand]})
    write_tsv(summary_dir / "qc_strand_counts.tsv", strand_rows, ["set", "strand", "count"])

    context_rows = []
    context_order = ("gene_body", "antisense_gene_body", "intergenic_unannotated")
    for label, rows in (
        ("positive_all", positive_rows),
        ("positive_matched", matched_positive_rows),
        ("negative_matched", negative_rows),
    ):
        counts = Counter((row["genomic_context"], row["strand"]) for row in rows)
        for context_name in context_order:
            for strand in ("+", "-"):
                context_rows.append(
                    {
                        "set": label,
                        "genomic_context": context_name,
                        "strand": strand,
                        "count": counts[(context_name, strand)],
                    }
                )
    write_tsv(
        summary_dir / "qc_context_counts.tsv",
        context_rows,
        ["set", "genomic_context", "strand", "count"],
    )

    feature_rows = []
    distribution_header = ["feature", "set", "n", "mean", "sd", "min", "p25", "median", "p75", "max"]
    for feature in ("gc_content", "local_bg_signal", "context_rel_pos", "nearest_gene_distance"):
        for label, rows in (("positive_matched", matched_positive_rows), ("negative_matched", negative_rows)):
            record = {"feature": feature, "set": label}
            record.update(describe([row[feature] for row in rows]))
            feature_rows.append(record)
        feature_rows.append(
            {
                "feature": feature,
                "set": "positive_vs_negative_ks",
                "mean": ks_statistic(
                    [row[feature] for row in matched_positive_rows],
                    [row[feature] for row in negative_rows],
                ),
            }
        )
    write_tsv(summary_dir / "qc_feature_distributions.tsv", feature_rows, distribution_header)

    context_feature_rows = []
    context_distribution_header = [
        "genomic_context", "feature", "set", "n", "mean", "sd", "min",
        "p25", "median", "p75", "max",
    ]
    for context_name in context_order:
        positive_context_rows = [
            row for row in matched_positive_rows if row["genomic_context"] == context_name
        ]
        negative_context_rows = [
            row for row in negative_rows if row["genomic_context"] == context_name
        ]
        for feature in ("gc_content", "local_bg_signal", "context_rel_pos", "nearest_gene_distance"):
            for label, rows in (
                ("positive_matched", positive_context_rows),
                ("negative_matched", negative_context_rows),
            ):
                record = {"genomic_context": context_name, "feature": feature, "set": label}
                record.update(describe([row[feature] for row in rows]))
                context_feature_rows.append(record)
            context_feature_rows.append(
                {
                    "genomic_context": context_name,
                    "feature": feature,
                    "set": "positive_vs_negative_ks",
                    "mean": ks_statistic(
                        [row[feature] for row in positive_context_rows],
                        [row[feature] for row in negative_context_rows],
                    ),
                }
            )
    write_tsv(
        summary_dir / "qc_feature_distributions_by_context.tsv",
        context_feature_rows,
        context_distribution_header,
    )

    match_source_counts = Counter(row["match_source"] for row in negative_rows)
    write_tsv(
        summary_dir / "qc_match_source_counts.tsv",
        [
            {"match_source": source, "n_pairs": count}
            for source, count in sorted(match_source_counts.items())
        ],
        ["match_source", "n_pairs"],
    )

    paired_rows = []
    negative_by_positive = {row["matched_positive_id"]: row for row in negative_rows}
    for positive in matched_positive_rows:
        negative = negative_by_positive[positive["window_id"]]
        relative_difference = (
            abs(float(positive["context_rel_pos"]) - float(negative["context_rel_pos"]))
            if positive["context_rel_pos"] != "" and negative["context_rel_pos"] != ""
            else ""
        )
        distance_difference = (
            abs(
                math.log1p(float(positive["nearest_gene_distance"]))
                - math.log1p(float(negative["nearest_gene_distance"]))
            )
            if positive["nearest_gene_distance"] != "" and negative["nearest_gene_distance"] != ""
            else ""
        )
        paired_rows.append(
            {
                "positive_id": positive["window_id"],
                "negative_id": negative["window_id"],
                "genomic_context": positive["genomic_context"],
                "strand": positive["strand"],
                "match_source": negative["match_source"],
                "gc_abs_diff": abs(float(positive["gc_content"]) - float(negative["gc_content"])),
                "log1p_bg_abs_diff": abs(
                    math.log1p(float(positive["local_bg_signal"]))
                    - math.log1p(float(negative["local_bg_signal"]))
                ),
                "context_rel_abs_diff": relative_difference,
                "nearest_gene_logdist_abs_diff": distance_difference,
                "match_score": negative["match_score"],
            }
        )
    write_tsv(
        summary_dir / "qc_paired_match_differences.tsv",
        paired_rows,
        [
            "positive_id", "negative_id", "genomic_context", "strand", "match_source",
            "gc_abs_diff", "log1p_bg_abs_diff", "context_rel_abs_diff",
            "nearest_gene_logdist_abs_diff", "match_score",
        ],
    )

    overlap_checks = {
        "negative_overlap_l200_summit_consensus": count_overlaps(negative_rows, basic_prefix),
        "negative_overlap_positive_or_forbidden": count_overlaps(negative_rows, negative_prefix),
        "negative_duplicate_centers": len(negative_rows)
        - len({(row["strand"], row["center_1based"]) for row in negative_rows}),
        "positive_window_length_not_201": sum(int(row["end"]) - int(row["start"]) != WINDOW_BP for row in positive_rows),
        "negative_window_length_not_201": sum(int(row["end"]) - int(row["start"]) != WINDOW_BP for row in negative_rows),
        "positive_contains_N": sum("N" in row["sequence"] for row in positive_rows),
        "negative_contains_N": sum("N" in row["sequence"] for row in negative_rows),
        "negative_nonpositive_background": sum(float(row["local_bg_signal"]) <= 0 for row in negative_rows),
        "pair_strand_mismatch": sum(
            positive["strand"] != negative_by_positive[positive["window_id"]]["strand"]
            for positive in matched_positive_rows
        ),
        "pair_context_mismatch": sum(
            positive["genomic_context"]
            != negative_by_positive[positive["window_id"]]["genomic_context"]
            for positive in matched_positive_rows
        ),
    }
    write_tsv(
        summary_dir / "qc_overlap_and_validity.tsv",
        [{"check": key, "count": value} for key, value in overlap_checks.items()],
        ["check", "count"],
    )

    all_matched = len(matched_positive_rows) == len(positive_rows) == len(negative_rows)
    checks_pass = all(value == 0 for value in overlap_checks.values())
    status = "PASS" if all_matched and checks_pass else "FAIL"
    positive_context_counts = Counter(row["genomic_context"] for row in positive_rows)
    negative_context_counts = Counter(row["genomic_context"] for row in negative_rows)
    summary = {
        "status": status,
        "formal_samples": ",".join(SAMPLES),
        "chromosome": CHROM,
        "chromosome_length": chrom_length,
        "window_bp": WINDOW_BP,
        "random_seed": SEED,
        "candidate_grid_step": GRID_STEP,
        "positive_all": len(positive_rows),
        "positive_matched": len(matched_positive_rows),
        "negative_matched": len(negative_rows),
        "total_matched_rows": len(combined_rows),
        "unmatched_positive": len(positive_rows) - len(matched_positive_rows),
        "unmatched_reasons": ";".join(f"{key}={value}" for key, value in sorted(unmatched_reasons.items())),
        "candidate_windows": total_candidates,
        "candidate_context_counts": ";".join(f"{key}={candidate_context_counts[key]}" for key in context_order),
        "positive_context_counts": ";".join(f"{key}={positive_context_counts[key]}" for key in context_order),
        "negative_context_counts": ";".join(f"{key}={negative_context_counts[key]}" for key in context_order),
        "genes_plus": len(genes_by_strand["+"]),
        "genes_minus": len(genes_by_strand["-"]),
        "basic_forbidden_bases_plus": sum(basic_mask["+"]),
        "basic_forbidden_bases_minus": sum(basic_mask["-"]),
        "negative_forbidden_bases_plus": sum(negative_mask["+"]),
        "negative_forbidden_bases_minus": sum(negative_mask["-"]),
        "signal_input_rows_total": sum(signal_rows.values()),
        "background_bin_width_log1p": BG_BIN_WIDTH,
        "max_background_bin_radius": MAX_BG_RADIUS,
        "matching_rule": "same_RNA_strand_same_genomic_context_then_local_background_GC_and_gene_relative_position_or_nearest_gene_distance",
        "forbidden_rule": "no_overlap_with_any_l200_cluster_any_sample_summit10_merged_consensus_event_or_positive201_window",
    }
    for sample in SAMPLES:
        summary[f"signal_input_rows_{sample}"] = signal_rows[sample]
    with (summary_dir / "matched_negative_summary.tsv").open("w") as handle:
        handle.write("parameter\tvalue\n")
        for key, value in summary.items():
            handle.write(f"{key}\t{value}\n")

    print(f"status={status}")
    print(f"positive_all={len(positive_rows)}")
    print(f"positive_matched={len(matched_positive_rows)}")
    print(f"negative_matched={len(negative_rows)}")
    print(f"unmatched_positive={len(positive_rows) - len(matched_positive_rows)}")
    print(f"candidate_windows={total_candidates}")
    print(f"summary={summary_dir / 'matched_negative_summary.tsv'}")


if __name__ == "__main__":
    main()
