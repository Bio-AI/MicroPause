#!/usr/bin/env python3

import bisect
import csv
import json
import platform
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


SEED = 42
N_REPEATS = 10
STRICT_DISTANCE_BP = 500
BASE = Path("/data/szhao_data/03_Bacterial")
FEATURE_DIR = BASE / "results/model_input/shared_summit_201bp_stratified_all_negative_v1/features/full_feature_rf_v2_dnashape"
MODEL_DIR = BASE / "results/model_rf/full_feature_rf_v2_dnashape_seed42_strict500"
MATRIX = FEATURE_DIR / "ecoli_full_feature_rf_v2_dnashape_matrix.npz"
FEATURES_TSV = FEATURE_DIR / "feature_names.tsv"
ROW_META_TSV = FEATURE_DIR / "row_metadata.tsv"
MODEL_PATH = MODEL_DIR / "random_forest_model.joblib"
OUTDIR = MODEL_DIR / "permutation_importance_group_seed42"

GROUPS_IN_ORDER = [
    "DNA_shape_DNAshapeR",
    "positional_nucleotide",
    "stacking_energy",
    "RNA_DNA_hybrid_approx",
    "RNA_hairpin_MFE",
    "G4_features_python",
    "GC_composition",
    "kmer3",
    "kmer4",
    "kmer5",
]


def read_tsv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path, rows, header):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_strict_keep_mask(row_meta, split):
    by_ch_split = defaultdict(list)
    for i, row in enumerate(row_meta):
        by_ch_split[(row["chrom"], split[i])].append((int(row["center_1based"]), i))

    centers_by_ch_split = {}
    for key, items in by_ch_split.items():
        items.sort()
        centers_by_ch_split[key] = [center for center, _ in items]

    keep = np.ones(len(row_meta), dtype=bool)
    split_names = sorted(set(split))
    for i, row in enumerate(row_meta):
        center = int(row["center_1based"])
        for other_split in split_names:
            if other_split == split[i]:
                continue
            centers = centers_by_ch_split.get((row["chrom"], other_split), [])
            left = bisect.bisect_left(centers, center - STRICT_DISTANCE_BP)
            if left < len(centers) and centers[left] <= center + STRICT_DISTANCE_BP:
                keep[i] = False
                break
    return keep


def summarize(rows, group):
    subset = [row for row in rows if row["feature_group"] == group]
    auc_drops = np.array([row["auroc_drop"] for row in subset], dtype=float)
    auprc_drops = np.array([row["auprc_drop"] for row in subset], dtype=float)
    perm_auc = np.array([row["permuted_auroc"] for row in subset], dtype=float)
    perm_auprc = np.array([row["permuted_auprc"] for row in subset], dtype=float)
    return {
        "feature_group": group,
        "n_features": subset[0]["n_features"],
        "n_repeats": len(subset),
        "baseline_auroc": subset[0]["baseline_auroc"],
        "baseline_auprc": subset[0]["baseline_auprc"],
        "permuted_auroc_mean": float(perm_auc.mean()),
        "permuted_auroc_sd": float(perm_auc.std(ddof=1)) if len(perm_auc) > 1 else 0.0,
        "auroc_drop_mean": float(auc_drops.mean()),
        "auroc_drop_sd": float(auc_drops.std(ddof=1)) if len(auc_drops) > 1 else 0.0,
        "permuted_auprc_mean": float(perm_auprc.mean()),
        "permuted_auprc_sd": float(perm_auprc.std(ddof=1)) if len(perm_auprc) > 1 else 0.0,
        "auprc_drop_mean": float(auprc_drops.mean()),
        "auprc_drop_sd": float(auprc_drops.std(ddof=1)) if len(auprc_drops) > 1 else 0.0,
    }


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    print("GROUP_PERMUTATION_IMPORTANCE_START", flush=True)
    print(f"model\t{MODEL_PATH}", flush=True)
    print(f"matrix\t{MATRIX}", flush=True)
    print(f"seed\t{SEED}", flush=True)
    print(f"n_repeats\t{N_REPEATS}", flush=True)

    row_meta = read_tsv(ROW_META_TSV)
    feature_rows = read_tsv(FEATURES_TSV)
    feature_rows.sort(key=lambda row: int(row["feature_index"]))

    matrix = np.load(MATRIX, allow_pickle=True)
    x = matrix["X"]
    y = matrix["y"].astype(np.int8)
    split = matrix["split"].astype(str)

    keep = build_strict_keep_mask(row_meta, split)
    test_idx = np.where(keep & (split == "test"))[0]
    x_test = x[test_idx].copy()
    y_test = y[test_idx]

    model = joblib.load(MODEL_PATH)
    baseline_score = model.predict_proba(x_test)[:, 1]
    baseline_auroc = float(roc_auc_score(y_test, baseline_score))
    baseline_auprc = float(average_precision_score(y_test, baseline_score))
    print(f"test_rows\t{len(test_idx)}", flush=True)
    print(f"baseline_auroc\t{baseline_auroc:.8f}", flush=True)
    print(f"baseline_auprc\t{baseline_auprc:.8f}", flush=True)

    groups_to_indices = defaultdict(list)
    for row in feature_rows:
        groups_to_indices[row["feature_group"]].append(int(row["feature_index"]))

    missing = [group for group in GROUPS_IN_ORDER if group not in groups_to_indices]
    if missing:
        raise RuntimeError(f"Missing feature groups: {missing}")

    repeat_rows = []
    for group_i, group in enumerate(GROUPS_IN_ORDER):
        cols = np.array(groups_to_indices[group], dtype=int)
        for repeat in range(N_REPEATS):
            rng = np.random.default_rng(SEED + group_i * 1000 + repeat)
            perm = rng.permutation(x_test.shape[0])
            x_perm = x_test.copy()
            x_perm[:, cols] = x_test[perm][:, cols]
            score = model.predict_proba(x_perm)[:, 1]
            perm_auroc = float(roc_auc_score(y_test, score))
            perm_auprc = float(average_precision_score(y_test, score))
            row = {
                "feature_group": group,
                "repeat": repeat,
                "n_features": int(len(cols)),
                "n_test": int(len(test_idx)),
                "baseline_auroc": baseline_auroc,
                "baseline_auprc": baseline_auprc,
                "permuted_auroc": perm_auroc,
                "permuted_auprc": perm_auprc,
                "auroc_drop": baseline_auroc - perm_auroc,
                "auprc_drop": baseline_auprc - perm_auprc,
            }
            repeat_rows.append(row)
            print(
                "PERM\t{}\trepeat={}\tn_features={}\tAUROC_DROP={:.6f}\tAUPRC_DROP={:.6f}".format(
                    group, repeat, len(cols), row["auroc_drop"], row["auprc_drop"]
                ),
                flush=True,
            )

    repeat_header = [
        "feature_group", "repeat", "n_features", "n_test",
        "baseline_auroc", "baseline_auprc",
        "permuted_auroc", "permuted_auprc",
        "auroc_drop", "auprc_drop",
    ]
    write_tsv(OUTDIR / "group_permutation_importance_repeats.tsv", repeat_rows, repeat_header)

    summary_rows = [summarize(repeat_rows, group) for group in GROUPS_IN_ORDER]
    summary_rows.sort(key=lambda row: row["auroc_drop_mean"], reverse=True)
    summary_header = [
        "feature_group", "n_features", "n_repeats",
        "baseline_auroc", "baseline_auprc",
        "permuted_auroc_mean", "permuted_auroc_sd",
        "auroc_drop_mean", "auroc_drop_sd",
        "permuted_auprc_mean", "permuted_auprc_sd",
        "auprc_drop_mean", "auprc_drop_sd",
    ]
    write_tsv(OUTDIR / "group_permutation_importance_summary.tsv", summary_rows, summary_header)

    with open(OUTDIR / "run_metadata.json", "w") as handle:
        json.dump(
            {
                "seed": SEED,
                "n_repeats": N_REPEATS,
                "strict_distance_bp": STRICT_DISTANCE_BP,
                "model": str(MODEL_PATH),
                "matrix": str(MATRIX),
                "feature_names": str(FEATURES_TSV),
                "row_metadata": str(ROW_META_TSV),
                "output_dir": str(OUTDIR),
                "test_rows": int(len(test_idx)),
                "baseline_auroc": baseline_auroc,
                "baseline_auprc": baseline_auprc,
                "groups": GROUPS_IN_ORDER,
                "python": sys.version,
                "platform": platform.platform(),
                "numpy_version": np.__version__,
                "sklearn_version": __import__("sklearn").__version__,
            },
            handle,
            indent=2,
            sort_keys=True,
        )

    print("GROUP_PERMUTATION_IMPORTANCE_DONE", flush=True)
    print(f"output_dir\t{OUTDIR}", flush=True)


if __name__ == "__main__":
    main()
