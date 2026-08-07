#!/usr/bin/env python3

import argparse
import bisect
import math
import random
from array import array
from collections import Counter, defaultdict
from pathlib import Path


BASE = Path("/data/szhao_data/03_Bacterial")
SAMPLES = [
    "SRR1232430",
    "SRR1603659",
    "SRR24324338",
    "SRR24324339",
    "SRR24324340",
]

CHROM = "NC_000913.3"
WINDOW_BP = 201
HALF = 100
SEED = 42
GRID_STEP = 5

FASTA = BASE / "ref/ecoli_MG1655_NC_000913.3.fna"
GFF = BASE / "ref/ecoli_MG1655_NC_000913.3.gff"
EVENT_BED = BASE / "results/consensus_summit10_l200/ecoli_summit10_l200_d2.support_ge2.events.merged.bed"
OUTDIR = BASE / "results/model_input/shared_summit_201bp_stratified_all_negative_v1"
BG_BIN_WIDTH = 0.25
MAX_BG_RADIUS = 48
BG_WEIGHT = 3.0
REL_WEIGHT = 1.0
GC_WEIGHT = 1.0
DIST_WEIGHT = 0.5


def parse_attrs(attr_text):
    attrs = {}
    for part in attr_text.split(";"):
        if not part:
            continue
        if "=" in part:
            key, value = part.split("=", 1)
            attrs[key] = value
    return attrs


def read_fasta(path):
    seqs = {}
    name = None
    chunks = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(chunks).upper()
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if name is not None:
            seqs[name] = "".join(chunks).upper()
    if CHROM not in seqs:
        raise RuntimeError(f"Chromosome {CHROM} not found in {path}")
    return seqs[CHROM]


def revcomp(seq):
    table = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    return seq.translate(table)[::-1].upper()


def strand_oriented_seq(genome, start0, end0, strand):
    seq = genome[start0:end0].upper()
    if strand == "-":
        return revcomp(seq)
    return seq


def gc_fraction(seq):
    if not seq:
        return 0.0
    gc = seq.count("G") + seq.count("C")
    return gc / len(seq)


def read_genes(gff_path):
    genes_by_strand = {"+": [], "-": []}
    with open(gff_path) as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9:
                continue
            chrom, source, ftype, start, end, score, strand, phase, attrs = fields
            if chrom != CHROM or ftype != "gene" or strand not in genes_by_strand:
                continue
            attr = parse_attrs(attrs)
            start1 = int(start)
            end1 = int(end)
            gene = {
                "chrom": chrom,
                "start1": start1,
                "end1": end1,
                "start0": start1 - 1,
                "end0": end1,
                "strand": strand,
                "gene_id": attr.get("ID", ""),
                "gene_name": attr.get("gene", attr.get("Name", "")),
                "locus_tag": attr.get("locus_tag", ""),
                "gene_biotype": attr.get("gene_biotype", ""),
                "length": end1 - start1 + 1,
            }
            genes_by_strand[strand].append(gene)
    for strand in genes_by_strand:
        genes_by_strand[strand].sort(key=lambda g: (g["start0"], g["end0"]))
    return genes_by_strand


def gene_indexes(genes_by_strand):
    starts = {}
    for strand, genes in genes_by_strand.items():
        starts[strand] = [g["start0"] for g in genes]
    return starts


def find_gene(pos1, strand, genes_by_strand, starts_by_strand):
    genes = genes_by_strand[strand]
    starts = starts_by_strand[strand]
    pos0 = pos1 - 1
    idx = bisect.bisect_right(starts, pos0)
    best = None
    best_len = None
    j = idx - 1
    while j >= 0 and genes[j]["start0"] <= pos0:
        g = genes[j]
        if g["end0"] > pos0:
            glen = g["length"]
            if best is None or glen < best_len:
                best = g
                best_len = glen
        if best is not None and genes[j]["end0"] <= pos0:
            break
        j -= 1
        if idx - j > 20:
            break
    return best


def gene_rel_pos(pos1, gene):
    if gene is None:
        return ""
    if gene["length"] <= 1:
        return 0.0
    if gene["strand"] == "+":
        return (pos1 - gene["start1"]) / (gene["length"] - 1)
    return (gene["end1"] - pos1) / (gene["length"] - 1)


def add_interval(mask, start0, end0):
    start0 = max(0, int(start0))
    end0 = min(len(mask), int(end0))
    if end0 > start0:
        mask[start0:end0] = b"\x01" * (end0 - start0)


def read_bed_intervals(path):
    with open(path) as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 6:
                fields = line.rstrip("\n").split()
            if len(fields) < 6:
                continue
            chrom = fields[0]
            if chrom != CHROM:
                continue
            yield int(fields[1]), int(fields[2]), fields[5]


def mark_bed(mask_by_strand, bed_path):
    if not bed_path.exists():
        raise FileNotFoundError(bed_path)
    for start0, end0, strand in read_bed_intervals(bed_path):
        if strand in mask_by_strand:
            add_interval(mask_by_strand[strand], start0, end0)


def make_mask_prefix(mask):
    prefix = array("I", [0]) * (len(mask) + 1)
    total = 0
    for i, value in enumerate(mask):
        total += value
        prefix[i + 1] = total
    return prefix


def interval_clean(prefix, start0, end0):
    if start0 < 0 or end0 > len(prefix) - 1:
        return False
    return prefix[end0] - prefix[start0] == 0


def load_signal_arrays(chrom_len):
    signal = {
        "+": array("d", [0.0]) * (chrom_len + 1),
        "-": array("d", [0.0]) * (chrom_len + 1),
    }
    total_rows = 0
    for sample in SAMPLES:
        path = BASE / sample / f"{sample}.trimmed.RNAstrand.3end.paraclu_input.tsv"
        if not path.exists():
            raise FileNotFoundError(path)
        with open(path) as handle:
            for line in handle:
                if not line.strip():
                    continue
                chrom, strand, pos, count = line.rstrip("\n").split("\t")[:4]
                if chrom != CHROM or strand not in signal:
                    continue
                p = int(pos)
                if 1 <= p <= chrom_len:
                    signal[strand][p] += float(count)
                    total_rows += 1
    return signal, total_rows


def make_signal_prefix(signal_array, forbidden_mask=None):
    prefix = array("d", [0.0]) * len(signal_array)
    total = 0.0
    if forbidden_mask is None:
        for p in range(1, len(signal_array)):
            total += signal_array[p]
            prefix[p] = total
    else:
        for p in range(1, len(signal_array)):
            if forbidden_mask[p - 1] == 0:
                total += signal_array[p]
            prefix[p] = total
    return prefix


def signal_sum(prefix, start0, end0):
    start0 = max(0, start0)
    end0 = min(len(prefix) - 1, end0)
    if end0 <= start0:
        return 0.0
    return prefix[end0] - prefix[start0]


def read_events(path):
    events = []
    with open(path) as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 6:
                fields = line.rstrip("\n").split()
            chrom, start0, end0, event_id, support, strand = fields[:6]
            if chrom != CHROM:
                continue
            events.append(
                {
                    "chrom": chrom,
                    "start0": int(start0),
                    "end0": int(end0),
                    "event_id": event_id,
                    "support": support,
                    "strand": strand,
                }
            )
    return events


def choose_shared_summit(event, signal):
    strand = event["strand"]
    start0 = event["start0"]
    end0 = event["end0"]
    center_pos1 = (start0 + end0 + 1) // 2
    best_signal = None
    best_positions = []
    for pos1 in range(start0 + 1, end0 + 1):
        value = signal[strand][pos1]
        if best_signal is None or value > best_signal:
            best_signal = value
            best_positions = [pos1]
        elif value == best_signal:
            best_positions.append(pos1)
    summit = min(best_positions, key=lambda p: (abs(p - center_pos1), p))
    return summit, best_signal if best_signal is not None else 0.0, len(best_positions), center_pos1


def row_common_fields(chrom, start0, end0, strand, window_id, seq, y, source):
    return {
        "chrom": chrom,
        "start": start0,
        "end": end0,
        "strand": strand,
        "window_id": window_id,
        "sequence": seq,
        "y_binary": y,
        "source": source,
    }


def annotate_gene_fields(row, pos1, gene):
    row["center_1based"] = pos1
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
                "gene_rel_pos": gene_rel_pos(pos1, gene),
            }
        )


def describe(values):
    clean = [float(v) for v in values if v != "" and v is not None and not math.isnan(float(v))]
    if not clean:
        return {"n": 0, "mean": "", "sd": "", "min": "", "p25": "", "median": "", "p75": "", "max": ""}
    clean.sort()
    n = len(clean)
    mean = sum(clean) / n
    if n > 1:
        var = sum((x - mean) ** 2 for x in clean) / (n - 1)
        sd = math.sqrt(var)
    else:
        sd = 0.0

    def quantile(q):
        if n == 1:
            return clean[0]
        pos = q * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return clean[lo]
        return clean[lo] * (hi - pos) + clean[hi] * (pos - lo)

    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "min": clean[0],
        "p25": quantile(0.25),
        "median": quantile(0.5),
        "p75": quantile(0.75),
        "max": clean[-1],
    }


def ks_statistic(a, b):
    a = sorted(float(x) for x in a if x != "")
    b = sorted(float(x) for x in b if x != "")
    if not a or not b:
        return ""
    i = 0
    j = 0
    n = len(a)
    m = len(b)
    d = 0.0
    while i < n and j < m:
        x = min(a[i], b[j])
        while i < n and a[i] <= x:
            i += 1
        while j < m and b[j] <= x:
            j += 1
        d = max(d, abs(i / n - j / m))
    return d


def write_tsv(path, rows, header):
    with open(path, "w") as out:
        out.write("\t".join(header) + "\n")
        for row in rows:
            out.write("\t".join(str(row.get(col, "")) for col in header) + "\n")


def build_forbidden_masks(chrom_len):
    basic = {"+": bytearray(chrom_len), "-": bytearray(chrom_len)}
    for sample in SAMPLES:
        for name in ["plus", "minus"]:
            mark_bed(basic, BASE / f"results/consensus/per_sample_bed/{sample}.paraclu.cut.{name}.bed")
    for sample in SAMPLES:
        for name in ["plus", "minus"]:
            mark_bed(
                basic,
                BASE / f"results/consensus_summit10_l200/per_sample_bed/{sample}.summit10.l200.d2.{name}.bed",
            )
    mark_bed(basic, EVENT_BED)
    return basic


def opposite_strand(strand):
    return "-" if strand == "+" else "+"


def all_gene_index(genes_by_strand):
    genes = []
    for strand_genes in genes_by_strand.values():
        genes.extend(strand_genes)
    genes.sort(key=lambda g: (g["start0"], g["end0"]))
    starts = [g["start0"] for g in genes]
    return genes, starts


def distance_to_gene(pos0, gene):
    if gene["start0"] <= pos0 < gene["end0"]:
        return 0
    if pos0 < gene["start0"]:
        return gene["start0"] - pos0
    return pos0 - (gene["end0"] - 1)


def nearest_gene_distance(pos1, all_genes, all_starts):
    pos0 = pos1 - 1
    idx = bisect.bisect_left(all_starts, pos0)
    best = None
    lo = max(0, idx - 20)
    hi = min(len(all_genes), idx + 21)
    for j in range(lo, hi):
        dist = distance_to_gene(pos0, all_genes[j])
        if best is None or dist < best:
            best = dist
            if best == 0:
                break
    return best if best is not None else ""


def classify_context(pos1, strand, genes_by_strand, starts_by_strand, all_genes, all_starts):
    same_gene = find_gene(pos1, strand, genes_by_strand, starts_by_strand)
    if same_gene is not None:
        return {
            "genomic_context": "gene_body",
            "context_gene": same_gene,
            "context_rel_pos": gene_rel_pos(pos1, same_gene),
            "nearest_gene_distance": 0,
        }
    anti_gene = find_gene(pos1, opposite_strand(strand), genes_by_strand, starts_by_strand)
    if anti_gene is not None:
        return {
            "genomic_context": "antisense_gene_body",
            "context_gene": anti_gene,
            "context_rel_pos": gene_rel_pos(pos1, anti_gene),
            "nearest_gene_distance": 0,
        }
    return {
        "genomic_context": "intergenic_unannotated",
        "context_gene": None,
        "context_rel_pos": "",
        "nearest_gene_distance": nearest_gene_distance(pos1, all_genes, all_starts),
    }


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


def background_bin(value):
    return int(round(math.log1p(max(0.0, float(value))) / BG_BIN_WIDTH))


def build_candidates(genome, genes_by_strand, starts_by_strand, all_genes, all_starts, negative_prefix, signal_bg_prefix):
    candidates_by_context_bg = defaultdict(list)
    context_counts = Counter()
    total = 0
    for strand in ["+", "-"]:
        for pos1 in range(HALF + 1, len(genome) - HALF + 1, GRID_STEP):
            start0 = pos1 - HALF - 1
            end0 = pos1 + HALF
            if not interval_clean(negative_prefix[strand], start0, end0):
                continue
            seq = strand_oriented_seq(genome, start0, end0, strand)
            if len(seq) != WINDOW_BP or "N" in seq:
                continue
            bg = signal_sum(signal_bg_prefix[strand], start0, end0)
            if bg <= 0:
                continue
            context = classify_context(pos1, strand, genes_by_strand, starts_by_strand, all_genes, all_starts)
            gc = gc_fraction(seq)
            bg_bin = background_bin(bg)
            rec = (
                pos1,
                start0,
                end0,
                strand,
                context["genomic_context"],
                context["context_gene"]["gene_id"] if context["context_gene"] is not None else "",
                gc,
                bg,
                context["context_rel_pos"],
                context["nearest_gene_distance"],
                bg_bin,
            )
            candidates_by_context_bg[(context["genomic_context"], strand, bg_bin)].append(rec)
            context_counts[context["genomic_context"]] += 1
            total += 1
    for candidates in candidates_by_context_bg.values():
        random.shuffle(candidates)
    return candidates_by_context_bg, context_counts, total


def candidate_score(pos_row, candidate):
    _, _, _, _, context_name, _, gc, bg, rel, dist, _ = candidate
    pos_gc = float(pos_row["gc_content"])
    pos_bg = float(pos_row["local_bg_signal"])
    score = (
        BG_WEIGHT * abs(math.log1p(bg) - math.log1p(pos_bg))
        + GC_WEIGHT * (abs(gc - pos_gc) / 0.02)
    )
    if context_name in {"gene_body", "antisense_gene_body"}:
        pos_rel = float(pos_row["context_rel_pos"])
        score += REL_WEIGHT * (abs(float(rel) - pos_rel) / 0.10)
    else:
        pos_dist = float(pos_row["nearest_gene_distance"])
        score += DIST_WEIGHT * abs(math.log1p(float(dist)) - math.log1p(pos_dist))
    return score


def select_negative_for_positive(pos_row, candidates_by_context_bg, used):
    strand = pos_row["strand"]
    context_name = pos_row["genomic_context"]
    gc = float(pos_row["gc_content"])
    rel = float(pos_row["context_rel_pos"]) if pos_row["context_rel_pos"] != "" else None
    dist = float(pos_row["nearest_gene_distance"]) if pos_row["nearest_gene_distance"] != "" else None
    pos_bg_bin = background_bin(pos_row["local_bg_signal"])
    for radius in range(MAX_BG_RADIUS + 1):
        bins = [pos_bg_bin] if radius == 0 else [pos_bg_bin - radius, pos_bg_bin + radius]
        best = []
        for bg_bin in bins:
            for cand in candidates_by_context_bg.get((context_name, strand, bg_bin), []):
                key = (cand[3], cand[0])
                if key in used:
                    continue
                gc_diff = abs(cand[6] - gc)
                if context_name in {"gene_body", "antisense_gene_body"}:
                    rel_diff = abs(float(cand[8]) - rel)
                    if radius <= 4 and (rel_diff > 0.20 or gc_diff > 0.10):
                        continue
                    if radius <= 12 and (rel_diff > 0.35 or gc_diff > 0.15):
                        continue
                else:
                    dist_diff = abs(math.log1p(float(cand[9])) - math.log1p(dist))
                    if radius <= 4 and (dist_diff > 2.0 or gc_diff > 0.10):
                        continue
                    if radius <= 12 and (dist_diff > 4.0 or gc_diff > 0.15):
                        continue
                best.append((candidate_score(pos_row, cand), cand))
        if best:
            best.sort(key=lambda x: x[0])
            _, cand = best[0]
            used.add((cand[3], cand[0]))
            return cand, f"{context_name}_same_strand_bg_radius_{radius}"
    return None, "unmatched_no_candidate"


def count_overlaps(rows, prefix_by_strand):
    n = 0
    for row in rows:
        strand = row["strand"]
        if not interval_clean(prefix_by_strand[strand], int(row["start"]), int(row["end"])):
            n += 1
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default=str(OUTDIR))
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    genome = read_fasta(FASTA)
    chrom_len = len(genome)
    genes_by_strand = read_genes(GFF)
    starts_by_strand = gene_indexes(genes_by_strand)
    all_genes, all_starts = all_gene_index(genes_by_strand)
    signal, signal_rows = load_signal_arrays(chrom_len)
    basic_mask = build_forbidden_masks(chrom_len)
    basic_prefix = {s: make_mask_prefix(basic_mask[s]) for s in ["+", "-"]}
    signal_bg_prefix = {s: make_signal_prefix(signal[s], basic_mask[s]) for s in ["+", "-"]}

    events = read_events(EVENT_BED)
    shared_summit_rows = []
    positive_rows = []
    edge_filtered = 0
    n_filtered = 0
    no_gene_positive = 0

    for event in events:
        strand = event["strand"]
        summit_pos1, summit_signal, tie_count, event_center1 = choose_shared_summit(event, signal)
        summit_start0 = summit_pos1 - 1
        shared_summit_rows.append(
            {
                "chrom": CHROM,
                "start": summit_start0,
                "end": summit_start0 + 1,
                "name": event["event_id"] + "_shared_summit",
                "score": summit_signal,
                "strand": strand,
                "event_id": event["event_id"],
                "event_start": event["start0"],
                "event_end": event["end0"],
                "event_support": event["support"],
                "event_center_1based": event_center1,
                "shared_summit_1based": summit_pos1,
                "tie_count": tie_count,
            }
        )
        start0 = summit_pos1 - HALF - 1
        end0 = summit_pos1 + HALF
        if start0 < 0 or end0 > chrom_len:
            edge_filtered += 1
            continue
        seq = strand_oriented_seq(genome, start0, end0, strand)
        if len(seq) != WINDOW_BP:
            edge_filtered += 1
            continue
        if "N" in seq:
            n_filtered += 1
            continue
        gene = find_gene(summit_pos1, strand, genes_by_strand, starts_by_strand)
        if gene is None:
            no_gene_positive += 1
        context = classify_context(summit_pos1, strand, genes_by_strand, starts_by_strand, all_genes, all_starts)
        row = row_common_fields(
            CHROM,
            start0,
            end0,
            strand,
            event["event_id"] + "_shared_summit_201bp",
            seq,
            1,
            "shared_summit_positive_201bp",
        )
        annotate_gene_fields(row, summit_pos1, gene)
        annotate_context_fields(row, context)
        row.update(
            {
                "event_id": event["event_id"],
                "event_start": event["start0"],
                "event_end": event["end0"],
                "event_support": event["support"],
                "event_length": event["end0"] - event["start0"],
                "shared_summit_1based": summit_pos1,
                "shared_summit_signal": summit_signal,
                "shared_summit_tie_count": tie_count,
                "gc_content": gc_fraction(seq),
                "local_bg_signal": signal_sum(signal_bg_prefix[strand], start0, end0),
                "matched_positive_id": "",
                "match_source": "",
                "match_score": "",
            }
        )
        positive_rows.append(row)

    negative_mask = {s: bytearray(basic_mask[s]) for s in ["+", "-"]}
    for row in positive_rows:
        add_interval(negative_mask[row["strand"]], int(row["start"]), int(row["end"]))
    negative_prefix = {s: make_mask_prefix(negative_mask[s]) for s in ["+", "-"]}

    candidates_by_context_bg, candidate_context_counts, total_candidates = build_candidates(
        genome, genes_by_strand, starts_by_strand, all_genes, all_starts, negative_prefix, signal_bg_prefix
    )

    used = set()
    matched_pos_rows = []
    negative_rows = []
    unmatched_reasons = Counter()

    matchable = list(positive_rows)
    matchable.sort(key=lambda r: (r["genomic_context"], background_bin(r["local_bg_signal"])), reverse=True)

    for pos in matchable:
        cand, match_source = select_negative_for_positive(
            pos, candidates_by_context_bg, used
        )
        if cand is None:
            unmatched_reasons[match_source] += 1
            continue
        pos = dict(pos)
        pos["match_source"] = match_source
        pos["matched_positive_id"] = pos["window_id"]
        neg_pos1, start0, end0, strand, context_name, context_gene_id, gc, bg, rel, nearest_dist, bg_bin = cand
        seq = strand_oriented_seq(genome, start0, end0, strand)
        gene = find_gene(neg_pos1, strand, genes_by_strand, starts_by_strand)
        context = classify_context(neg_pos1, strand, genes_by_strand, starts_by_strand, all_genes, all_starts)
        neg = row_common_fields(
            CHROM,
            start0,
            end0,
            strand,
            "negative_for_" + pos["window_id"],
            seq,
            0,
            "stratified_bgmatched_negative_201bp",
        )
        annotate_gene_fields(neg, neg_pos1, gene)
        annotate_context_fields(neg, context)
        score = candidate_score(pos, cand)
        neg.update(
            {
                "event_id": "",
                "event_start": "",
                "event_end": "",
                "event_support": "",
                "event_length": "",
                "shared_summit_1based": "",
                "shared_summit_signal": "",
                "shared_summit_tie_count": "",
                "gc_content": gc,
                "local_bg_signal": bg,
                "matched_positive_id": pos["window_id"],
                "match_source": match_source,
                "match_score": score,
            }
        )
        pos["match_score"] = score
        matched_pos_rows.append(pos)
        negative_rows.append(neg)

    all_rows = matched_pos_rows + negative_rows
    all_rows.sort(key=lambda r: (r["y_binary"], r["strand"], int(r["start"]), r["window_id"]))

    shared_bed_header = [
        "chrom",
        "start",
        "end",
        "name",
        "score",
        "strand",
        "event_id",
        "event_start",
        "event_end",
        "event_support",
        "event_center_1based",
        "shared_summit_1based",
        "tie_count",
    ]
    main_header = [
        "chrom",
        "start",
        "end",
        "strand",
        "window_id",
        "sequence",
        "y_binary",
        "source",
        "center_1based",
        "event_id",
        "event_start",
        "event_end",
        "event_support",
        "event_length",
        "shared_summit_1based",
        "shared_summit_signal",
        "shared_summit_tie_count",
        "gene_id",
        "gene_name",
        "locus_tag",
        "gene_biotype",
        "gene_start",
        "gene_end",
        "gene_strand",
        "gene_rel_pos",
        "genomic_context",
        "context_gene_id",
        "context_gene_name",
        "context_locus_tag",
        "context_gene_strand",
        "context_gene_start",
        "context_gene_end",
        "context_rel_pos",
        "nearest_gene_distance",
        "gc_content",
        "local_bg_signal",
        "matched_positive_id",
        "match_source",
        "match_score",
    ]

    write_tsv(outdir / "ecoli_summit10_l200_shared_summits.bed", shared_summit_rows, shared_bed_header)
    write_tsv(outdir / "ecoli_shared_summit_positive201_all.tsv", positive_rows, main_header)
    write_tsv(outdir / "ecoli_shared_summit_positive201_matched.tsv", matched_pos_rows, main_header)
    write_tsv(outdir / "ecoli_shared_summit_negative201_matched.tsv", negative_rows, main_header)
    write_tsv(outdir / "ecoli_shared_summit_posneg201_matched.tsv", all_rows, main_header)

    strand_counts = []
    for label, rows in [("positive_all", positive_rows), ("positive_matched", matched_pos_rows), ("negative_matched", negative_rows)]:
        c = Counter(r["strand"] for r in rows)
        for strand in ["+", "-"]:
            strand_counts.append({"set": label, "strand": strand, "count": c.get(strand, 0)})
    write_tsv(outdir / "qc_strand_counts.tsv", strand_counts, ["set", "strand", "count"])

    context_count_rows = []
    for label, rows in [("positive_all", positive_rows), ("positive_matched", matched_pos_rows), ("negative_matched", negative_rows)]:
        c = Counter((r["genomic_context"], r["strand"]) for r in rows)
        for context_name in ["gene_body", "antisense_gene_body", "intergenic_unannotated"]:
            for strand in ["+", "-"]:
                context_count_rows.append(
                    {
                        "set": label,
                        "genomic_context": context_name,
                        "strand": strand,
                        "count": c.get((context_name, strand), 0),
                    }
                )
    write_tsv(outdir / "qc_context_counts.tsv", context_count_rows, ["set", "genomic_context", "strand", "count"])

    qc_dist_rows = []
    for feature in ["gc_content", "local_bg_signal", "context_rel_pos", "nearest_gene_distance"]:
        for label, rows in [("positive_matched", matched_pos_rows), ("negative_matched", negative_rows)]:
            d = describe([r[feature] for r in rows])
            out = {"feature": feature, "set": label}
            out.update(d)
            qc_dist_rows.append(out)
        ks = ks_statistic(
            [r[feature] for r in matched_pos_rows],
            [r[feature] for r in negative_rows],
        )
        qc_dist_rows.append({"feature": feature, "set": "positive_vs_negative_ks", "n": "", "mean": ks, "sd": "", "min": "", "p25": "", "median": "", "p75": "", "max": ""})
    write_tsv(outdir / "qc_feature_distributions.tsv", qc_dist_rows, ["feature", "set", "n", "mean", "sd", "min", "p25", "median", "p75", "max"])

    qc_context_dist_rows = []
    for context_name in ["gene_body", "antisense_gene_body", "intergenic_unannotated"]:
        pos_rows = [r for r in matched_pos_rows if r["genomic_context"] == context_name]
        neg_rows = [r for r in negative_rows if r["genomic_context"] == context_name]
        for feature in ["gc_content", "local_bg_signal", "context_rel_pos", "nearest_gene_distance"]:
            for label, rows in [("positive_matched", pos_rows), ("negative_matched", neg_rows)]:
                d = describe([r[feature] for r in rows])
                out = {"genomic_context": context_name, "feature": feature, "set": label}
                out.update(d)
                qc_context_dist_rows.append(out)
            ks = ks_statistic([r[feature] for r in pos_rows], [r[feature] for r in neg_rows])
            qc_context_dist_rows.append({"genomic_context": context_name, "feature": feature, "set": "positive_vs_negative_ks", "n": "", "mean": ks, "sd": "", "min": "", "p25": "", "median": "", "p75": "", "max": ""})
    write_tsv(outdir / "qc_feature_distributions_by_context.tsv", qc_context_dist_rows, ["genomic_context", "feature", "set", "n", "mean", "sd", "min", "p25", "median", "p75", "max"])

    paired_rows = []
    neg_by_pos = {r["matched_positive_id"]: r for r in negative_rows}
    for pos in matched_pos_rows:
        neg = neg_by_pos[pos["window_id"]]
        if pos["context_rel_pos"] != "" and neg["context_rel_pos"] != "":
            context_rel_abs_diff = abs(float(pos["context_rel_pos"]) - float(neg["context_rel_pos"]))
        else:
            context_rel_abs_diff = ""
        if pos["nearest_gene_distance"] != "" and neg["nearest_gene_distance"] != "":
            nearest_gene_logdist_abs_diff = abs(math.log1p(float(pos["nearest_gene_distance"])) - math.log1p(float(neg["nearest_gene_distance"])))
        else:
            nearest_gene_logdist_abs_diff = ""
        paired_rows.append(
            {
                "positive_id": pos["window_id"],
                "negative_id": neg["window_id"],
                "genomic_context": pos["genomic_context"],
                "match_source": neg["match_source"],
                "gc_abs_diff": abs(float(pos["gc_content"]) - float(neg["gc_content"])),
                "log1p_bg_abs_diff": abs(math.log1p(float(pos["local_bg_signal"])) - math.log1p(float(neg["local_bg_signal"]))),
                "context_rel_abs_diff": context_rel_abs_diff,
                "nearest_gene_logdist_abs_diff": nearest_gene_logdist_abs_diff,
                "match_score": neg["match_score"],
            }
        )
    write_tsv(outdir / "qc_paired_match_differences.tsv", paired_rows, ["positive_id", "negative_id", "genomic_context", "match_source", "gc_abs_diff", "log1p_bg_abs_diff", "context_rel_abs_diff", "nearest_gene_logdist_abs_diff", "match_score"])

    overlap_rows = [
        {"check": "negative_overlap_paraclu_summit_consensus", "count": count_overlaps(negative_rows, basic_prefix)},
        {"check": "negative_overlap_positive_or_forbidden", "count": count_overlaps(negative_rows, negative_prefix)},
        {"check": "negative_duplicate_centers", "count": len(negative_rows) - len({(r["strand"], r["center_1based"]) for r in negative_rows})},
        {"check": "positive_window_length_not_201", "count": sum(1 for r in positive_rows if int(r["end"]) - int(r["start"]) != WINDOW_BP)},
        {"check": "negative_window_length_not_201", "count": sum(1 for r in negative_rows if int(r["end"]) - int(r["start"]) != WINDOW_BP)},
        {"check": "positive_contains_N", "count": sum(1 for r in positive_rows if "N" in r["sequence"])},
        {"check": "negative_contains_N", "count": sum(1 for r in negative_rows if "N" in r["sequence"])},
    ]
    write_tsv(outdir / "qc_overlap_and_validity.tsv", overlap_rows, ["check", "count"])

    positive_context_counts = Counter(r["genomic_context"] for r in positive_rows)
    matched_positive_context_counts = Counter(r["genomic_context"] for r in matched_pos_rows)
    negative_context_counts = Counter(r["genomic_context"] for r in negative_rows)
    status = "ok" if len(matched_pos_rows) == len(positive_rows) and len(negative_rows) == len(positive_rows) else "warning_unmatched"
    summary = {
        "status": status,
        "samples": ",".join(SAMPLES),
        "fasta": str(FASTA),
        "gff": str(GFF),
        "event_bed": str(EVENT_BED),
        "chrom": CHROM,
        "chrom_len": chrom_len,
        "window_bp": WINDOW_BP,
        "random_seed": SEED,
        "negative_candidate_grid_step": GRID_STEP,
        "raw_consensus_events": len(events),
        "shared_summits": len(shared_summit_rows),
        "positive_all_after_edge_N_filter": len(positive_rows),
        "positive_edge_filtered": edge_filtered,
        "positive_N_filtered": n_filtered,
        "positive_not_in_same_strand_gene": no_gene_positive,
        "positive_matchable_all_stratified": len(matchable),
        "positive_matched": len(matched_pos_rows),
        "negative_matched": len(negative_rows),
        "total_matched_rows": len(all_rows),
        "signal_input_rows_read": signal_rows,
        "genes_plus": len(genes_by_strand["+"]),
        "genes_minus": len(genes_by_strand["-"]),
        "negative_candidates_all_context_bg": total_candidates,
        "negative_candidate_context_counts": ";".join(f"{k}={candidate_context_counts.get(k, 0)}" for k in ["gene_body", "antisense_gene_body", "intergenic_unannotated"]),
        "positive_context_counts": ";".join(f"{k}={positive_context_counts.get(k, 0)}" for k in ["gene_body", "antisense_gene_body", "intergenic_unannotated"]),
        "matched_positive_context_counts": ";".join(f"{k}={matched_positive_context_counts.get(k, 0)}" for k in ["gene_body", "antisense_gene_body", "intergenic_unannotated"]),
        "negative_context_counts": ";".join(f"{k}={negative_context_counts.get(k, 0)}" for k in ["gene_body", "antisense_gene_body", "intergenic_unannotated"]),
        "negative_matching_strategy": "v1_all_site_stratified_background_prioritized",
        "background_bin_width_log1p": BG_BIN_WIDTH,
        "max_background_bin_radius": MAX_BG_RADIUS,
        "match_score": f"{BG_WEIGHT}*abs(log1p_background_diff)+{GC_WEIGHT}*(gc_diff/0.02)+{REL_WEIGHT}*(context_rel_diff/0.10 for gene_body/antisense)+{DIST_WEIGHT}*abs(log1p_nearest_gene_distance_diff for intergenic)",
        "unmatched_reasons": ";".join(f"{k}={v}" for k, v in sorted(unmatched_reasons.items())),
        "shared_summit_rule": "within each merged support>=2 consensus event, sum RNA-strand-corrected 3end counts across five formal samples on the same strand; choose the max-signal 1bp position; ties choose closest to event center",
        "positive_rule": "201bp strand-oriented window centered on shared summit: 100bp upstream + summit base + 100bp downstream",
        "context_rule": "mutually exclusive context labels by center position and RNA strand: gene_body if center overlaps same-strand gene; otherwise antisense_gene_body if center overlaps opposite-strand gene; otherwise intergenic_unannotated",
        "negative_rule": "matched 201bp same-strand same-context background windows with local 3end background > 0; no overlap with l200 paraclu clusters, summit10 intervals, merged consensus events, or positive windows; priority order: log1p(local 3end background), context relative position or nearest-gene distance, GC percent, same RNA strand and same genomic context",
    }
    with open(outdir / "ecoli_shared_summit_posneg201_matched.summary.tsv", "w") as out:
        out.write("parameter\tvalue\n")
        for key, value in summary.items():
            out.write(f"{key}\t{value}\n")

    print("Finished shared-summit 201bp all-site stratified matched-negative data construction.")
    for key, value in summary.items():
        print(f"{key}\t{value}")


if __name__ == "__main__":
    main()
