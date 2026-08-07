#!/usr/bin/env python3

import bisect
import csv
import json
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score


SEED = 42
STRICT_DISTANCE_BP = 500
BASE = Path("/data/szhao_data/03_Bacterial")
FEATURE_DIR = BASE / "results/model_input/shared_summit_201bp_stratified_all_negative_v1/features/full_feature_rf_v2_dnashape"
MATRIX = FEATURE_DIR / "ecoli_full_feature_rf_v2_dnashape_matrix.npz"
FEATURES_TSV = FEATURE_DIR / "feature_names.tsv"
ROW_META_TSV = FEATURE_DIR / "row_metadata.tsv"
OUTDIR = BASE / "results/model_rf/full_feature_rf_v2_dnashape_seed42_strict500"


def read_tsv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path, rows, header):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def metric_row(split_name, y_true, score):
    return {
        "split": split_name,
        "n": int(len(y_true)),
        "positive": int(np.sum(y_true == 1)),
        "negative": int(np.sum(y_true == 0)),
        "auroc": float(roc_auc_score(y_true, score)),
        "auprc": float(average_precision_score(y_true, score)),
    }


def build_strict_keep_mask(row_meta, y, split):
    by_ch_split = defaultdict(list)
    for i, row in enumerate(row_meta):
        chrom = row["chrom"]
        split_name = split[i]
        center = int(row["center_1based"])
        by_ch_split[(chrom, split_name)].append((center, i))

    centers_by_ch_split = {}
    for key, items in by_ch_split.items():
        items.sort()
        centers_by_ch_split[key] = ([center for center, _ in items], [idx for _, idx in items])

    keep = np.ones(len(row_meta), dtype=bool)
    split_names = sorted(set(split))
    for i, row in enumerate(row_meta):
        chrom = row["chrom"]
        current_split = split[i]
        center = int(row["center_1based"])
        for other_split in split_names:
            if other_split == current_split:
                continue
            centers, indices = centers_by_ch_split.get((chrom, other_split), ([], []))
            left = bisect.bisect_left(centers, center - STRICT_DISTANCE_BP)
            if left < len(centers) and centers[left] <= center + STRICT_DISTANCE_BP:
                keep[i] = False
                break

    qc_rows = []
    for split_name in ["train", "val", "test"]:
        for label in [0, 1]:
            original = int(np.sum((split == split_name) & (y == label)))
            kept = int(np.sum(keep & (split == split_name) & (y == label)))
            qc_rows.append(
                {
                    "split": split_name,
                    "label": label,
                    "original_n": original,
                    "kept_n": kept,
                    "removed_n": original - kept,
                }
            )
    return keep, qc_rows


def verify_cross_split_distance(row_meta, split, keep):
    kept_rows = [
        (i, row["chrom"], split[i], int(row["center_1based"]), row["window_id"])
        for i, row in enumerate(row_meta)
        if keep[i]
    ]
    by_ch_split = defaultdict(list)
    for i, chrom, split_name, center, window_id in kept_rows:
        by_ch_split[(chrom, split_name)].append((center, i, window_id))
    for key in by_ch_split:
        by_ch_split[key].sort()

    min_dist = None
    min_pair = None
    pair_count_le_threshold = 0
    split_names = sorted({item[2] for item in kept_rows})
    for i, chrom, split_name, center, window_id in kept_rows:
        for other_split in split_names:
            if other_split == split_name:
                continue
            items = by_ch_split.get((chrom, other_split), [])
            centers = [item[0] for item in items]
            pos = bisect.bisect_left(centers, center)
            for j in [pos - 1, pos]:
                if 0 <= j < len(items):
                    other_center, other_i, other_window_id = items[j]
                    dist = abs(center - other_center)
                    if min_dist is None or dist < min_dist:
                        min_dist = dist
                        min_pair = {
                            "row_i": i,
                            "window_i": window_id,
                            "split_i": split_name,
                            "center_i": center,
                            "row_j": other_i,
                            "window_j": other_window_id,
                            "split_j": other_split,
                            "center_j": other_center,
                            "distance_bp": dist,
                        }
                    if dist <= STRICT_DISTANCE_BP:
                        pair_count_le_threshold += 1
    return min_dist, min_pair, pair_count_le_threshold


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    feature_rows = read_tsv(FEATURES_TSV)
    feature_rows.sort(key=lambda row: int(row["feature_index"]))
    row_meta = read_tsv(ROW_META_TSV)

    matrix = np.load(MATRIX, allow_pickle=True)
    x = matrix["X"]
    y = matrix["y"].astype(np.int8)
    split = matrix["split"].astype(str)
    feature_names = matrix["feature_names"].astype(str)

    keep, strict_qc_rows = build_strict_keep_mask(row_meta, y, split)
    min_dist, min_pair, pair_count_le_threshold = verify_cross_split_distance(row_meta, split, keep)
    write_tsv(
        OUTDIR / "strict500_filter_qc.tsv",
        strict_qc_rows,
        ["split", "label", "original_n", "kept_n", "removed_n"],
    )

    train_idx = np.where(keep & (split == "train"))[0]
    val_idx = np.where(keep & (split == "val"))[0]
    test_idx = np.where(keep & (split == "test"))[0]

    rf_params = {
        "n_estimators": 500,
        "random_state": SEED,
        "n_jobs": -1,
        "max_features": "sqrt",
        "bootstrap": True,
        "criterion": "gini",
        "min_samples_leaf": 1,
        "class_weight": None,
    }
    clf = RandomForestClassifier(**rf_params)

    print("STRICT500_RF_START", flush=True)
    print(f"matrix\t{MATRIX}", flush=True)
    print(f"rows_original\t{x.shape[0]}", flush=True)
    print(f"rows_kept\t{int(keep.sum())}", flush=True)
    print(f"features\t{x.shape[1]}", flush=True)
    print(f"strict_distance_bp\t{STRICT_DISTANCE_BP}", flush=True)
    print(f"cross_split_min_center_distance_after_filter\t{min_dist}", flush=True)
    print(f"cross_split_pairs_le_threshold_after_filter\t{pair_count_le_threshold}", flush=True)
    print(f"train_rows\t{len(train_idx)}", flush=True)
    print(f"val_rows\t{len(val_idx)}", flush=True)
    print(f"test_rows\t{len(test_idx)}", flush=True)
    print(f"seed\t{SEED}", flush=True)

    clf.fit(x[train_idx], y[train_idx])

    metrics = []
    scores_by_split = {}
    for split_name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        score = clf.predict_proba(x[idx])[:, 1]
        scores_by_split[split_name] = score
        metrics.append(metric_row(split_name, y[idx], score))
    write_tsv(OUTDIR / "metrics.tsv", metrics, ["split", "n", "positive", "negative", "auroc", "auprc"])

    prediction_rows = []
    for split_name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        score = scores_by_split[split_name]
        for local_i, row_i in enumerate(idx):
            meta = row_meta[int(row_i)]
            prediction_rows.append(
                {
                    "row_index": int(row_i),
                    "window_id": meta["window_id"],
                    "split": split_name,
                    "y_true": int(y[row_i]),
                    "rf_score": float(score[local_i]),
                    "chrom": meta["chrom"],
                    "start": meta["start"],
                    "end": meta["end"],
                    "center_1based": meta["center_1based"],
                    "genomic_block_id": meta["genomic_block_id"],
                }
            )
    write_tsv(
        OUTDIR / "predictions_all_splits.tsv",
        prediction_rows,
        ["row_index", "window_id", "split", "y_true", "rf_score", "chrom", "start", "end", "center_1based", "genomic_block_id"],
    )

    importances = clf.feature_importances_
    importance_rows = []
    group_importance = defaultdict(float)
    group_counts = defaultdict(int)
    for i, importance in enumerate(importances):
        group = feature_rows[i]["feature_group"]
        group_importance[group] += float(importance)
        group_counts[group] += 1
        importance_rows.append(
            {
                "feature_index": i,
                "feature_name": feature_names[i],
                "feature_group": group,
                "gini_importance": float(importance),
            }
        )
    importance_rows.sort(key=lambda row: row["gini_importance"], reverse=True)
    write_tsv(
        OUTDIR / "feature_importance_gini.tsv",
        importance_rows,
        ["feature_index", "feature_name", "feature_group", "gini_importance"],
    )
    group_rows = [
        {
            "feature_group": group,
            "n_features": group_counts[group],
            "gini_importance_sum": group_importance[group],
            "gini_importance_mean": group_importance[group] / group_counts[group],
        }
        for group in sorted(group_importance)
    ]
    group_rows.sort(key=lambda row: row["gini_importance_sum"], reverse=True)
    write_tsv(
        OUTDIR / "feature_group_importance_gini.tsv",
        group_rows,
        ["feature_group", "n_features", "gini_importance_sum", "gini_importance_mean"],
    )

    joblib.dump(clf, OUTDIR / "random_forest_model.joblib", compress=3)
    with open(OUTDIR / "run_metadata.json", "w") as handle:
        json.dump(
            {
                "seed": SEED,
                "strict_distance_bp": STRICT_DISTANCE_BP,
                "rf_params": rf_params,
                "matrix": str(MATRIX),
                "feature_names": str(FEATURES_TSV),
                "row_metadata": str(ROW_META_TSV),
                "output_dir": str(OUTDIR),
                "rows_original": int(x.shape[0]),
                "rows_kept": int(keep.sum()),
                "cross_split_min_center_distance_after_filter": min_dist,
                "cross_split_pairs_le_threshold_after_filter": pair_count_le_threshold,
                "cross_split_min_pair_after_filter": min_pair,
                "python": sys.version,
                "platform": platform.platform(),
                "numpy_version": np.__version__,
                "sklearn_version": __import__("sklearn").__version__,
            },
            handle,
            indent=2,
            sort_keys=True,
        )

    print("STRICT500_RF_DONE", flush=True)
    for row in metrics:
        print(
            f"METRIC\t{row['split']}\tn={row['n']}\tpos={row['positive']}\tneg={row['negative']}\t"
            f"AUROC={row['auroc']:.6f}\tAUPRC={row['auprc']:.6f}",
            flush=True,
        )
    print(f"output_dir\t{OUTDIR}", flush=True)


if __name__ == "__main__":
    main()
