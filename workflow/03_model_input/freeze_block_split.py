#!/usr/bin/env python3

import argparse
import bisect
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


DATA_DIR = None
INPUT = None
CHROM = ""
CHROM_LEN = 0
EXPECTED_ROWS = None
EXPECTED_POSITIVES = None
EXPECTED_STRICT_ROWS = None
WINDOW_BP = 201
BLOCK_SIZE = 50000
SPLIT_SEED = 42
STRICT_DISTANCE_BP = 500
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
N_ATTEMPTS = 80000
CONTEXTS = ["gene_body", "antisense_gene_body", "intergenic_unannotated"]
LABELS = ["1", "0"]
BG_BIN_WIDTH = 0.5
MAX_BG_BIN = 24
GC_BIN_WIDTH = 0.05
MAX_GC_BIN = 20


def read_rows(path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        input_header = list(reader.fieldnames or [])
        required = {
            "chrom", "start", "end", "strand", "window_id", "sequence",
            "y_binary", "center_1based", "genomic_context", "gc_content",
            "local_bg_signal",
        }
        missing = sorted(required.difference(input_header))
        if missing:
            raise RuntimeError(f"Input is missing required columns: {missing}")

        rows = []
        seen_window_ids = set()
        for row_index, row in enumerate(reader):
            if row["chrom"] != CHROM:
                raise RuntimeError(f"Unexpected chromosome at row {row_index}: {row['chrom']}")
            if row["y_binary"] not in LABELS:
                raise RuntimeError(f"Unexpected label at row {row_index}: {row['y_binary']}")
            if row["genomic_context"] not in CONTEXTS:
                raise RuntimeError(
                    f"Unexpected genomic_context at row {row_index}: {row['genomic_context']}"
                )
            if len(row["sequence"]) != WINDOW_BP or set(row["sequence"].upper()) - set("ACGT"):
                raise RuntimeError(f"Invalid 201 bp ACGT sequence at row {row_index}")
            if row["window_id"] in seen_window_ids:
                raise RuntimeError(f"Duplicate window_id: {row['window_id']}")
            seen_window_ids.add(row["window_id"])

            start0 = int(row["start"])
            end0 = int(row["end"])
            center = int(row["center_1based"])
            if end0 - start0 != WINDOW_BP:
                raise RuntimeError(f"BED window length is not 201 at row {row_index}")
            if center != start0 + 101 or end0 != center + 100:
                raise RuntimeError(f"Window/center coordinate mismatch at row {row_index}")
            if not (1 <= center <= CHROM_LEN):
                raise RuntimeError(f"Center outside chromosome at row {row_index}")

            block_id = (center - 1) // BLOCK_SIZE
            row["_original_row_index"] = str(row_index)
            row["genomic_block_size"] = str(BLOCK_SIZE)
            row["genomic_block_id"] = str(block_id)
            row["genomic_block_start"] = str(block_id * BLOCK_SIZE)
            row["genomic_block_end"] = str(min(CHROM_LEN, (block_id + 1) * BLOCK_SIZE))
            row["_log_bg_bin"] = str(
                min(MAX_BG_BIN, int(math.log1p(float(row["local_bg_signal"])) / BG_BIN_WIDTH))
            )
            row["_gc_bin"] = str(
                min(MAX_GC_BIN, int(float(row["gc_content"]) / GC_BIN_WIDTH))
            )
            rows.append(row)

    if EXPECTED_ROWS is not None and len(rows) != EXPECTED_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_ROWS} input rows, found {len(rows)}")
    label_counts = Counter(row["y_binary"] for row in rows)
    if EXPECTED_POSITIVES is not None and label_counts != Counter({"1": EXPECTED_POSITIVES, "0": EXPECTED_POSITIVES}):
        raise RuntimeError(f"Unexpected source label counts: {dict(label_counts)}")
    return rows, input_header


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
    output = Counter()
    for counts in vectors.values():
        for key in keys:
            output[key] += counts.get(key, 0)
    return output


def assignment_score(split_counts, global_count, keys):
    weights = {"total": 4.0, "label_1": 5.0, "label_0": 5.0}
    score = 0.0
    for split_name, ratio in RATIOS.items():
        for key in keys:
            target = global_count[key] * ratio
            if key.startswith("label_") and "_log_bg_bin_" in key:
                weight = 1.5
            elif key.startswith("label_") and "_gc_bin_" in key:
                weight = 0.8
            else:
                weight = weights.get(key, 2.0 if key.startswith("context_") else 1.0)
            observed = split_counts[split_name].get(key, 0)
            score += weight * ((observed - target) / math.sqrt(target + 1.0)) ** 2
    return score


def make_random_assignment(block_ids, rng):
    assignment = {}
    split_names = list(RATIOS)
    split_weights = [RATIOS[name] for name in split_names]
    for block_id in block_ids:
        value = rng.random()
        cumulative = 0.0
        chosen = split_names[-1]
        for split_name, weight in zip(split_names, split_weights):
            cumulative += weight
            if value <= cumulative:
                chosen = split_name
                break
        assignment[block_id] = chosen
    return assignment


def counts_for_assignment(assignment, vectors, keys):
    split_counts = {split_name: Counter() for split_name in RATIOS}
    block_counts = Counter(assignment.values())
    for block_id, split_name in assignment.items():
        for key in keys:
            split_counts[split_name][key] += vectors[block_id].get(key, 0)
    return split_counts, block_counts


def choose_assignment(vectors):
    keys = vector_keys()
    totals = global_counts(vectors, keys)
    block_ids = sorted(vectors)
    rng = random.Random(SPLIT_SEED)
    best = None
    for attempt in range(N_ATTEMPTS):
        assignment = make_random_assignment(block_ids, rng)
        split_counts, block_counts = counts_for_assignment(assignment, vectors, keys)
        if any(block_counts.get(split_name, 0) == 0 for split_name in RATIOS):
            continue
        score = assignment_score(split_counts, totals, keys)
        if best is None or score < best[0]:
            best = (score, attempt, assignment, split_counts, block_counts)
    if best is None:
        raise RuntimeError("No valid genomic block assignment found")
    return best, keys


def strict_keep_mask(rows):
    centers_by_split = defaultdict(list)
    for row in rows:
        centers_by_split[row["split"]].append(int(row["center_1based"]))
    for split_name in centers_by_split:
        centers_by_split[split_name].sort()

    split_names = sorted(centers_by_split)
    keep = []
    for row in rows:
        center = int(row["center_1based"])
        current_split = row["split"]
        row_keep = True
        for other_split in split_names:
            if other_split == current_split:
                continue
            centers = centers_by_split[other_split]
            left = bisect.bisect_left(centers, center - STRICT_DISTANCE_BP)
            if left < len(centers) and centers[left] <= center + STRICT_DISTANCE_BP:
                row_keep = False
                break
        keep.append(row_keep)
    return keep


def verify_cross_split_distance(rows, keep):
    by_split = defaultdict(list)
    for row, retained in zip(rows, keep):
        if retained:
            by_split[row["split"]].append(
                (int(row["center_1based"]), row["window_id"])
            )
    for split_name in by_split:
        by_split[split_name].sort()

    min_distance = None
    min_pair = None
    pair_count_le_threshold = 0
    split_names = sorted(by_split)
    for row, retained in zip(rows, keep):
        if not retained:
            continue
        center = int(row["center_1based"])
        current_split = row["split"]
        for other_split in split_names:
            if other_split == current_split:
                continue
            items = by_split[other_split]
            centers = [item[0] for item in items]
            position = bisect.bisect_left(centers, center)
            for candidate_index in (position - 1, position):
                if 0 <= candidate_index < len(items):
                    other_center, other_window_id = items[candidate_index]
                    distance = abs(center - other_center)
                    if min_distance is None or distance < min_distance:
                        min_distance = distance
                        min_pair = {
                            "left_window_id": row["window_id"],
                            "left_split": current_split,
                            "left_center": center,
                            "right_window_id": other_window_id,
                            "right_split": other_split,
                            "right_center": other_center,
                            "distance_bp": distance,
                        }
                    if distance <= STRICT_DISTANCE_BP:
                        pair_count_le_threshold += 1
    return min_distance, min_pair, pair_count_le_threshold


def describe(values):
    clean = sorted(float(value) for value in values if value not in ("", None))
    if not clean:
        return {"n": 0, "mean": "", "sd": "", "min": "", "p25": "", "median": "", "p75": "", "max": ""}
    n = len(clean)
    mean = sum(clean) / n
    sd = math.sqrt(sum((value - mean) ** 2 for value in clean) / (n - 1)) if n > 1 else 0.0

    def quantile(probability):
        if n == 1:
            return clean[0]
        position = probability * (n - 1)
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return clean[lower]
        return clean[lower] * (upper - position) + clean[upper] * (position - lower)

    return {
        "n": n, "mean": mean, "sd": sd, "min": clean[0], "p25": quantile(0.25),
        "median": quantile(0.5), "p75": quantile(0.75), "max": clean[-1],
    }


def ks_statistic(first, second):
    first = sorted(float(value) for value in first if value not in ("", None))
    second = sorted(float(value) for value in second if value not in ("", None))
    if not first or not second:
        return ""
    i = j = 0
    statistic = 0.0
    while i < len(first) and j < len(second):
        value = min(first[i], second[j])
        while i < len(first) and first[i] <= value:
            i += 1
        while j < len(second) and second[j] <= value:
            j += 1
        statistic = max(statistic, abs(i / len(first) - j / len(second)))
    return statistic


def write_tsv(path, rows, header):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--species", required=True, choices=("ecoli", "bsubtilis"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--contig", required=True)
    parser.add_argument("--contig-length", required=True, type=int)
    parser.add_argument("--expected-positives", required=True, type=int)
    parser.add_argument("--expected-strict-rows", required=True, type=int)
    parser.add_argument("--out-root", required=True, type=Path)
    args = parser.parse_args()
    global DATA_DIR, INPUT, CHROM, CHROM_LEN, EXPECTED_ROWS, EXPECTED_POSITIVES, EXPECTED_STRICT_ROWS
    INPUT, CHROM, CHROM_LEN = args.input, args.contig, args.contig_length
    EXPECTED_POSITIVES = args.expected_positives
    EXPECTED_ROWS = 2 * EXPECTED_POSITIVES
    EXPECTED_STRICT_ROWS = args.expected_strict_rows
    out_root = args.out_root.resolve()
    DATA_DIR = out_root.parent
    if not INPUT.is_file() or INPUT.is_symlink():
        raise FileNotFoundError(INPUT)
    if out_root.exists():
        raise RuntimeError(f"Refusing to overwrite work output root: {out_root}")

    block_dir = out_root / "block50kb_seed42"
    strict_dir = out_root / "block50kb_seed42_strict500_frozen"
    block_dir.mkdir(parents=True)
    strict_dir.mkdir(parents=True)

    rows, input_header = read_rows(INPUT)
    by_block, vectors = block_vectors(rows)
    best, keys = choose_assignment(vectors)
    best_score, best_attempt, assignment, split_counts, block_counts = best

    for row in rows:
        row["split"] = assignment[int(row["genomic_block_id"])]
        row["split_seed"] = str(SPLIT_SEED)

    output_header = input_header + [
        "genomic_block_size", "genomic_block_id", "genomic_block_start",
        "genomic_block_end", "split", "split_seed",
    ]
    block_tsv = block_dir / (args.species + "_shared_summit_posneg201_matched.block50kb_seed42_split.tsv")
    write_tsv(block_tsv, rows, output_header)

    assignment_rows = []
    for block_id in sorted(by_block):
        assignment_rows.append({
            "genomic_block_id": block_id,
            "genomic_block_start": block_id * BLOCK_SIZE,
            "genomic_block_end": min(CHROM_LEN, (block_id + 1) * BLOCK_SIZE),
            "split": assignment[block_id],
            "n_rows": len(by_block[block_id]),
            "n_positive": vectors[block_id].get("label_1", 0),
            "n_negative": vectors[block_id].get("label_0", 0),
        })
    assignment_header = [
        "genomic_block_id", "genomic_block_start", "genomic_block_end", "split",
        "n_rows", "n_positive", "n_negative",
    ]
    assignments_tsv = block_dir / "genomic_block50kb_seed42_assignments.tsv"
    write_tsv(assignments_tsv, assignment_rows, assignment_header)

    summary_rows = [
        {"metric": "status", "value": "PASS"},
        {"metric": "input", "value": str(INPUT)},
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
    for split_name in RATIOS:
        summary_rows.append({"metric": f"{split_name}_blocks", "value": block_counts.get(split_name, 0)})
        for key in keys:
            summary_rows.append({"metric": f"{split_name}_{key}", "value": split_counts[split_name].get(key, 0)})
    write_tsv(block_dir / "qc_split_summary.tsv", summary_rows, ["metric", "value"])

    count_rows = []
    for split_name in RATIOS:
        split_rows = [row for row in rows if row["split"] == split_name]
        for label in LABELS:
            for context in CONTEXTS:
                count_rows.append({
                    "split": split_name,
                    "y_binary": label,
                    "genomic_context": context,
                    "count": sum(
                        1 for row in split_rows
                        if row["y_binary"] == label and row["genomic_context"] == context
                    ),
                })
    write_tsv(
        block_dir / "qc_split_label_context_counts.tsv", count_rows,
        ["split", "y_binary", "genomic_context", "count"],
    )

    distribution_rows = []
    for feature in ["gc_content", "local_bg_signal"]:
        for split_name in RATIOS:
            split_rows = [row for row in rows if row["split"] == split_name]
            for label in ["all"] + LABELS:
                label_rows = [
                    row for row in split_rows if label == "all" or row["y_binary"] == label
                ]
                output = {"feature": feature, "split": split_name, "y_binary": label}
                output.update(describe([row[feature] for row in label_rows]))
                distribution_rows.append(output)
    write_tsv(
        block_dir / "qc_split_feature_distributions.tsv", distribution_rows,
        ["feature", "split", "y_binary", "n", "mean", "sd", "min", "p25", "median", "p75", "max"],
    )

    ks_rows = []
    for feature in ["gc_content", "local_bg_signal"]:
        for label in ["all"] + LABELS:
            reference = [
                row[feature] for row in rows
                if row["split"] == "train" and (label == "all" or row["y_binary"] == label)
            ]
            for split_name in ["val", "test"]:
                comparison = [
                    row[feature] for row in rows
                    if row["split"] == split_name and (label == "all" or row["y_binary"] == label)
                ]
                ks_rows.append({
                    "feature": feature,
                    "y_binary": label,
                    "comparison": f"train_vs_{split_name}",
                    "ks": ks_statistic(reference, comparison),
                })
    write_tsv(
        block_dir / "qc_split_feature_ks_train_vs_holdout.tsv", ks_rows,
        ["feature", "y_binary", "comparison", "ks"],
    )

    keep = strict_keep_mask(rows)
    min_distance, min_pair, pair_count_le_threshold = verify_cross_split_distance(rows, keep)
    if min_distance is None or min_distance <= STRICT_DISTANCE_BP:
        raise RuntimeError(f"strict500 verification failed: minimum distance={min_distance}")
    if pair_count_le_threshold != 0:
        raise RuntimeError(
            f"strict500 verification failed: {pair_count_le_threshold} retained cross-split pairs <=500"
        )

    retained_rows = [row for row, retained in zip(rows, keep) if retained]
    if len(retained_rows) != EXPECTED_STRICT_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_STRICT_ROWS} strict500 rows, found {len(retained_rows)}")
    strict_tsv = strict_dir / (args.species + "_posneg201.strict500_frozen.tsv")
    write_tsv(strict_tsv, retained_rows, output_header)

    retained_id_rows = [{
        "original_row_index": row["_original_row_index"],
        "window_id": row["window_id"],
        "split": row["split"],
        "y_binary": row["y_binary"],
        "genomic_block_id": row["genomic_block_id"],
    } for row in retained_rows]
    retained_ids_tsv = strict_dir / "strict500_retained_window_ids.tsv"
    write_tsv(
        retained_ids_tsv, retained_id_rows,
        ["original_row_index", "window_id", "split", "y_binary", "genomic_block_id"],
    )

    frozen_assignments_tsv = strict_dir / "genomic_block50kb_seed42_assignments.frozen.tsv"
    write_tsv(frozen_assignments_tsv, assignment_rows, assignment_header)

    freeze_qc_rows = []
    strict_split_counts = {}
    strict_label_counts = Counter(row["y_binary"] for row in retained_rows)
    for split_name in ["train", "val", "test"]:
        split_rows = [row for row in retained_rows if row["split"] == split_name]
        strict_split_counts[split_name] = len(split_rows)
        freeze_qc_rows.append({
            "split": split_name,
            "n": len(split_rows),
            "positive": sum(row["y_binary"] == "1" for row in split_rows),
            "negative": sum(row["y_binary"] == "0" for row in split_rows),
            "n_blocks": block_counts.get(split_name, 0),
        })
    freeze_qc_rows.append({
        "split": "all",
        "n": len(retained_rows),
        "positive": strict_label_counts.get("1", 0),
        "negative": strict_label_counts.get("0", 0),
        "n_blocks": len(by_block),
    })
    freeze_qc_tsv = strict_dir / "freeze_qc.tsv"
    write_tsv(
        freeze_qc_tsv, freeze_qc_rows,
        ["split", "n", "positive", "negative", "n_blocks"],
    )

    strict_filter_rows = []
    for split_name in ["train", "val", "test"]:
        for label in LABELS:
            original_n = sum(
                row["split"] == split_name and row["y_binary"] == label for row in rows
            )
            kept_n = sum(
                row["split"] == split_name and row["y_binary"] == label
                for row in retained_rows
            )
            strict_filter_rows.append({
                "split": split_name,
                "label": label,
                "original_n": original_n,
                "kept_n": kept_n,
                "removed_n": original_n - kept_n,
            })
    write_tsv(
        strict_dir / "strict500_filter_qc.tsv", strict_filter_rows,
        ["split", "label", "original_n", "kept_n", "removed_n"],
    )

    source_label_counts = Counter(row["y_binary"] for row in rows)
    frozen_files = [strict_tsv, freeze_qc_tsv, frozen_assignments_tsv, retained_ids_tsv]
    final_root = DATA_DIR / "splits"

    def final_path(path):
        return str(final_root / path.relative_to(out_root))

    manifest = {
        "dataset_name": args.species + "_shared_summit_posneg201_strict500_frozen",
        "species": args.species,
        "chromosome": CHROM,
        "chromosome_length": CHROM_LEN,
        "sequence_length": WINDOW_BP,
        "block_size_bp": BLOCK_SIZE,
        "split_seed": SPLIT_SEED,
        "split_ratios": RATIOS,
        "random_assignment_attempts": N_ATTEMPTS,
        "strict_distance_bp": STRICT_DISTANCE_BP,
        "strict_rule": "remove any window with a center within <=500 bp of any window assigned to a different split, irrespective of strand or label",
        "source_rows": len(rows),
        "source_label_counts": dict(source_label_counts),
        "block_counts": dict(block_counts),
        "strict_rows": len(retained_rows),
        "strict_label_counts": dict(strict_label_counts),
        "strict_split_counts": strict_split_counts,
        "strict_removed_rows": len(rows) - len(retained_rows),
        "cross_split_min_center_distance_bp": min_distance,
        "cross_split_min_pair": min_pair,
        "cross_split_pairs_le_500_after_filter": pair_count_le_threshold,
        "source_files": {
            str(INPUT): sha256_file(INPUT),
            final_path(block_tsv): sha256_file(block_tsv),
            final_path(assignments_tsv): sha256_file(assignments_tsv),
        },
        "frozen_files": {final_path(path): sha256_file(path) for path in frozen_files},
        "status": "PASS",
    }
    with (strict_dir / "freeze_manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print("status\tPASS", flush=True)
    print(f"source_rows\t{len(rows)}", flush=True)
    print(f"n_blocks\t{len(by_block)}", flush=True)
    print(f"best_attempt\t{best_attempt}", flush=True)
    print(f"best_assignment_score\t{best_score:.6f}", flush=True)
    for split_name in ["train", "val", "test"]:
        print(f"{split_name}_blocks\t{block_counts.get(split_name, 0)}", flush=True)
        print(f"{split_name}_source_rows\t{split_counts[split_name].get('total', 0)}", flush=True)
        print(f"{split_name}_strict_rows\t{strict_split_counts[split_name]}", flush=True)
    print(f"strict_rows\t{len(retained_rows)}", flush=True)
    print(f"strict_removed_rows\t{len(rows) - len(retained_rows)}", flush=True)
    print(f"cross_split_min_center_distance_bp\t{min_distance}", flush=True)
    print(f"cross_split_pairs_le_500_after_filter\t{pair_count_le_threshold}", flush=True)
    print(f"work_output_root\t{out_root}", flush=True)


if __name__ == "__main__":
    main()
