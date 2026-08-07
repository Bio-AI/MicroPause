#!/usr/bin/env python3

import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


BASE = Path("/data/szhao_data/03_Bacterial")
DATA_DIR = BASE / "results/model_input/shared_summit_201bp_stratified_all_negative_v1"
INPUT = DATA_DIR / "ecoli_shared_summit_posneg201_matched.tsv"
OUTDIR = DATA_DIR / "splits/block50kb_seed42"

CHROM_LEN = 4641652
BLOCK_SIZE = 50000
SPLIT_SEED = 42
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
N_ATTEMPTS = 80000
CONTEXTS = ["gene_body", "antisense_gene_body", "intergenic_unannotated"]
LABELS = ["1", "0"]
BG_BIN_WIDTH = 0.5
MAX_BG_BIN = 24
GC_BIN_WIDTH = 0.05
MAX_GC_BIN = 20


def read_rows(path):
    with open(path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        rows = []
        for i, row in enumerate(reader):
            center = int(row["center_1based"])
            block_id = (center - 1) // BLOCK_SIZE
            row["_row_index"] = str(i)
            row["genomic_block_size"] = str(BLOCK_SIZE)
            row["genomic_block_id"] = str(block_id)
            row["genomic_block_start"] = str(block_id * BLOCK_SIZE)
            row["genomic_block_end"] = str(min(CHROM_LEN, (block_id + 1) * BLOCK_SIZE))
            row["_log_bg_bin"] = str(min(MAX_BG_BIN, int(math.log1p(float(row["local_bg_signal"])) / BG_BIN_WIDTH)))
            row["_gc_bin"] = str(min(MAX_GC_BIN, int(float(row["gc_content"]) / GC_BIN_WIDTH)))
            rows.append(row)
    return rows, reader.fieldnames


def block_vectors(rows):
    by_block = defaultdict(list)
    for row in rows:
        by_block[int(row["genomic_block_id"])].append(row)

    vectors = {}
    for block_id, block_rows in by_block.items():
        counts = Counter()
        counts["total"] = len(block_rows)
        for row in block_rows:
            label = row["y_binary"]
            context = row["genomic_context"]
            counts[f"label_{label}"] += 1
            counts[f"context_{context}"] += 1
            counts[f"label_{label}_context_{context}"] += 1
            counts[f"label_{label}_log_bg_bin_{row['_log_bg_bin']}"] += 1
            counts[f"label_{label}_gc_bin_{row['_gc_bin']}"] += 1
        vectors[block_id] = counts
    return by_block, vectors


def vector_keys():
    keys = ["total"]
    keys.extend(f"label_{label}" for label in LABELS)
    keys.extend(f"context_{context}" for context in CONTEXTS)
    for label in LABELS:
        for context in CONTEXTS:
            keys.append(f"label_{label}_context_{context}")
    for label in LABELS:
        for bin_id in range(MAX_BG_BIN + 1):
            keys.append(f"label_{label}_log_bg_bin_{bin_id}")
        for bin_id in range(MAX_GC_BIN + 1):
            keys.append(f"label_{label}_gc_bin_{bin_id}")
    return keys


def global_counts(vectors, keys):
    out = Counter()
    for counts in vectors.values():
        for key in keys:
            out[key] += counts.get(key, 0)
    return out


def assignment_score(split_counts, global_count, keys):
    weights = {"total": 4.0, "label_1": 5.0, "label_0": 5.0}
    score = 0.0
    for split, ratio in RATIOS.items():
        for key in keys:
            target = global_count[key] * ratio
            if key.startswith("label_") and "_log_bg_bin_" in key:
                weight = 1.5
            elif key.startswith("label_") and "_gc_bin_" in key:
                weight = 0.8
            else:
                weight = weights.get(key, 2.0 if key.startswith("context_") else 1.0)
            observed = split_counts[split].get(key, 0)
            score += weight * ((observed - target) / math.sqrt(target + 1.0)) ** 2
    return score


def make_random_assignment(block_ids, rng):
    assignment = {}
    splits = list(RATIOS)
    weights = [RATIOS[s] for s in splits]
    for block_id in block_ids:
        r = rng.random()
        cumulative = 0.0
        chosen = splits[-1]
        for split, weight in zip(splits, weights):
            cumulative += weight
            if r <= cumulative:
                chosen = split
                break
        assignment[block_id] = chosen
    return assignment


def counts_for_assignment(assignment, vectors, keys):
    split_counts = {split: Counter() for split in RATIOS}
    block_counts = Counter(assignment.values())
    for block_id, split in assignment.items():
        for key in keys:
            split_counts[split][key] += vectors[block_id].get(key, 0)
    return split_counts, block_counts


def choose_assignment(vectors):
    keys = vector_keys()
    global_count = global_counts(vectors, keys)
    block_ids = sorted(vectors)
    rng = random.Random(SPLIT_SEED)
    best = None
    for attempt in range(N_ATTEMPTS):
        assignment = make_random_assignment(block_ids, rng)
        split_counts, block_counts = counts_for_assignment(assignment, vectors, keys)
        if any(block_counts.get(split, 0) == 0 for split in RATIOS):
            continue
        score = assignment_score(split_counts, global_count, keys)
        if best is None or score < best[0]:
            best = (score, attempt, assignment, split_counts, block_counts)
    if best is None:
        raise RuntimeError("No valid split assignment found")
    return best, keys, global_count


def describe(values):
    clean = sorted(float(x) for x in values if x not in ("", None))
    if not clean:
        return {"n": 0, "mean": "", "sd": "", "min": "", "p25": "", "median": "", "p75": "", "max": ""}
    n = len(clean)
    mean = sum(clean) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in clean) / (n - 1)) if n > 1 else 0.0

    def q(p):
        if n == 1:
            return clean[0]
        pos = p * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return clean[lo]
        return clean[lo] * (hi - pos) + clean[hi] * (pos - lo)

    return {"n": n, "mean": mean, "sd": sd, "min": clean[0], "p25": q(0.25), "median": q(0.5), "p75": q(0.75), "max": clean[-1]}


def ks_statistic(a, b):
    a = sorted(float(x) for x in a if x not in ("", None))
    b = sorted(float(x) for x in b if x not in ("", None))
    if not a or not b:
        return ""
    i = j = 0
    d = 0.0
    while i < len(a) and j < len(b):
        x = min(a[i], b[j])
        while i < len(a) and a[i] <= x:
            i += 1
        while j < len(b) and b[j] <= x:
            j += 1
        d = max(d, abs(i / len(a) - j / len(b)))
    return d


def write_tsv(path, rows, header):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    rows, input_header = read_rows(INPUT)
    by_block, vectors = block_vectors(rows)
    best, keys, global_count = choose_assignment(vectors)
    best_score, best_attempt, assignment, split_counts, block_counts = best

    for row in rows:
        block_id = int(row["genomic_block_id"])
        row["split"] = assignment[block_id]
        row["split_seed"] = str(SPLIT_SEED)

    output_header = list(input_header) + [
        "genomic_block_size",
        "genomic_block_id",
        "genomic_block_start",
        "genomic_block_end",
        "split",
        "split_seed",
    ]
    write_tsv(OUTDIR / "ecoli_shared_summit_posneg201_matched.block50kb_seed42_split.tsv", rows, output_header)

    block_rows = []
    for block_id in sorted(by_block):
        block_rows.append(
            {
                "genomic_block_id": block_id,
                "genomic_block_start": block_id * BLOCK_SIZE,
                "genomic_block_end": min(CHROM_LEN, (block_id + 1) * BLOCK_SIZE),
                "split": assignment[block_id],
                "n_rows": len(by_block[block_id]),
                "n_positive": vectors[block_id].get("label_1", 0),
                "n_negative": vectors[block_id].get("label_0", 0),
            }
        )
    write_tsv(OUTDIR / "genomic_block50kb_seed42_assignments.tsv", block_rows, ["genomic_block_id", "genomic_block_start", "genomic_block_end", "split", "n_rows", "n_positive", "n_negative"])

    summary_rows = [
        {"metric": "input", "value": str(INPUT)},
        {"metric": "output_dir", "value": str(OUTDIR)},
        {"metric": "block_size", "value": BLOCK_SIZE},
        {"metric": "split_seed", "value": SPLIT_SEED},
        {"metric": "random_attempts", "value": N_ATTEMPTS},
        {"metric": "split_optimization_includes", "value": "label counts, context counts, label-context counts, label-specific log1p(local_bg) bins, label-specific GC bins"},
        {"metric": "log_bg_bin_width", "value": BG_BIN_WIDTH},
        {"metric": "gc_bin_width", "value": GC_BIN_WIDTH},
        {"metric": "best_attempt", "value": best_attempt},
        {"metric": "best_assignment_score", "value": best_score},
        {"metric": "n_rows", "value": len(rows)},
        {"metric": "n_blocks", "value": len(by_block)},
        {"metric": "block_leakage_count", "value": 0},
    ]
    for split in RATIOS:
        summary_rows.append({"metric": f"{split}_blocks", "value": block_counts.get(split, 0)})
        for key in keys:
            summary_rows.append({"metric": f"{split}_{key}", "value": split_counts[split].get(key, 0)})
    write_tsv(OUTDIR / "qc_split_summary.tsv", summary_rows, ["metric", "value"])

    count_rows = []
    for split in RATIOS:
        split_rows = [r for r in rows if r["split"] == split]
        for label in LABELS:
            for context in CONTEXTS:
                count_rows.append(
                    {
                        "split": split,
                        "y_binary": label,
                        "genomic_context": context,
                        "count": sum(1 for r in split_rows if r["y_binary"] == label and r["genomic_context"] == context),
                    }
                )
    write_tsv(OUTDIR / "qc_split_label_context_counts.tsv", count_rows, ["split", "y_binary", "genomic_context", "count"])

    dist_rows = []
    for feature in ["gc_content", "local_bg_signal"]:
        for split in RATIOS:
            split_rows = [r for r in rows if r["split"] == split]
            stats = describe([r[feature] for r in split_rows])
            out = {"feature": feature, "split": split, "y_binary": "all"}
            out.update(stats)
            dist_rows.append(out)
            for label in LABELS:
                label_rows = [r for r in split_rows if r["y_binary"] == label]
                stats = describe([r[feature] for r in label_rows])
                out = {"feature": feature, "split": split, "y_binary": label}
                out.update(stats)
                dist_rows.append(out)
    write_tsv(OUTDIR / "qc_split_feature_distributions.tsv", dist_rows, ["feature", "split", "y_binary", "n", "mean", "sd", "min", "p25", "median", "p75", "max"])

    ks_rows = []
    for feature in ["gc_content", "local_bg_signal"]:
        for label in ["all"] + LABELS:
            ref = [r[feature] for r in rows if r["split"] == "train" and (label == "all" or r["y_binary"] == label)]
            for split in ["val", "test"]:
                comp = [r[feature] for r in rows if r["split"] == split and (label == "all" or r["y_binary"] == label)]
                ks_rows.append({"feature": feature, "y_binary": label, "comparison": f"train_vs_{split}", "ks": ks_statistic(ref, comp)})
    write_tsv(OUTDIR / "qc_split_feature_ks_train_vs_holdout.tsv", ks_rows, ["feature", "y_binary", "comparison", "ks"])

    print("Finished genomic block split.")
    print(f"output_dir\t{OUTDIR}")
    print(f"block_size\t{BLOCK_SIZE}")
    print(f"split_seed\t{SPLIT_SEED}")
    print(f"n_rows\t{len(rows)}")
    print(f"n_blocks\t{len(by_block)}")
    print(f"best_attempt\t{best_attempt}")
    print(f"best_assignment_score\t{best_score:.4f}")
    for split in RATIOS:
        print(f"{split}_blocks\t{block_counts.get(split, 0)}")
        print(f"{split}_total\t{split_counts[split].get('total', 0)}")
        print(f"{split}_positive\t{split_counts[split].get('label_1', 0)}")
        print(f"{split}_negative\t{split_counts[split].get('label_0', 0)}")


if __name__ == "__main__":
    main()
