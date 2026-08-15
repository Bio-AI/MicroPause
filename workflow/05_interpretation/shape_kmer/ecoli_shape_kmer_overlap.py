#!/usr/bin/env python3
"""P0 validity control: quantify how much of each DNA-shape feature's
variance is explained by k-mer(3/4/5) sequence-content features alone.

Motivation (gap checklist item 1): DNAshapeR shape values are a deterministic
function of local 5-mer sequence context (a lookup table), not an independent
physical measurement. Permutation importance and leave-one-group-out ablation
both show DNA_shape_DNAshapeR contributing far more test-AUROC drop than the
kmer3/4/5 groups combined, which is suspicious if shape is "just" a recoding
of the same k-mer information the model already has direct access to. This
script regresses each of the 225 shape features on the full kmer3+kmer4+kmer5
design matrix (1344 features, standardized, ridge-stabilized with a
negligible lambda for numerical conditioning only) using ONLY strict500
train-split rows, and reports R^2 per shape feature. This does NOT retrain
any classifier; it is a linear-algebra characterization of feature-space
redundancy, run once against the frozen feature matrix.

Interpretation guide (written into the output json, not asserted here):
  - High R^2 (~1.0) for a shape feature means it actually is recoverable from
    k-mer content alone -> the "shape has orthogonal information" claim would
    be false for that feature, but its large permutation-importance drop
    could still reflect that the model encodes the SAME sequence information
    more efficiently through shape summary statistics than through 1344
    sparse k-mer counts (a representation-efficiency argument, not new info).
  - Low R^2 for a shape feature means it captures information the kmer3/4/5
    counts do not (e.g. longer-range or non-local dependencies DNAshapeR's
    pentamer tables encode that raw k-mer counts, which ignore position,
    cannot reconstruct) -> genuine orthogonal contribution.

Inputs (frozen main line, read-only):
  results/model_input/shared_summit_201bp_stratified_all_negative_v1/
    features/full_feature_rf_v2_dnashape/{ecoli_full_feature_rf_v2_dnashape_matrix.npz, feature_names.tsv}
    splits/block50kb_seed42_strict500_frozen/strict500_retained_window_ids.tsv

Output:
  results/validity_controls_v1/shape_kmer_information_overlap/
    shape_kmer_r2_per_feature.tsv
    shape_kmer_r2_summary_by_type.tsv
    run_metadata.json
"""

import json
import os
import platform
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(os.environ.get("PAUSING_PROJECT_ROOT", "/data/szhao_data/03_xijun"))
DATASET_DIR = PROJECT_ROOT / "04_data/frozen_inputs/ecoli"
FEATURE_DIR = DATASET_DIR / "features/full_feature_rf_v2_dnashape"
MATRIX_NPZ = FEATURE_DIR / "ecoli_full_feature_rf_v2_dnashape_matrix.npz"
FEATURE_NAMES_TSV = FEATURE_DIR / "feature_names.tsv"
FROZEN_IDS_TSV = DATASET_DIR / "splits/block50kb_seed42_strict500_frozen/strict500_retained_window_ids.tsv"

OUTDIR = PROJECT_ROOT / "05_results/05_supplementary/ecoli/validity_controls/shape_kmer_information_overlap"
OUTDIR.mkdir(parents=True, exist_ok=True)

EXPECTED_TRAIN_ROWS = 49065
EXPECTED_KMER_FEATURES = 64 + 256 + 1024
EXPECTED_SHAPE_FEATURES = 225
RIDGE_REL_LAMBDA = 1e-6  # numerical conditioning only, negligible vs OLS


def classify_shape_feature(name):
    if "whole201" in name:
        return "whole201_summary_stat"
    if re.search(r"_rel_-?\d+$", name):
        return "positional_relative_value"
    return "windowed_summary_stat"  # e.g. upstream100/downstream100/hybrid/hairpin summaries


def main():
    matrix = np.load(MATRIX_NPZ, allow_pickle=True)
    X = matrix["X"]
    split_all = matrix["split"].astype(str)
    feat_names_npz = matrix["feature_names"].astype(str)

    fn = pd.read_csv(FEATURE_NAMES_TSV, sep="\t").sort_values("feature_index").reset_index(drop=True)
    assert (fn["feature_name"].values == feat_names_npz).all(), "feature_names.tsv order does not match npz feature_names"

    ids = pd.read_csv(FROZEN_IDS_TSV, sep="\t")
    train_idx = ids[ids["split"] == "train"]["original_row_index"].values
    assert len(train_idx) == EXPECTED_TRAIN_ROWS, f"expected {EXPECTED_TRAIN_ROWS} strict500 train rows, got {len(train_idx)}"

    kmer_cols = fn[fn["feature_group"].isin(["kmer3", "kmer4", "kmer5"])]["feature_index"].values
    shape_cols = fn[fn["feature_group"] == "DNA_shape_DNAshapeR"]["feature_index"].values
    shape_names = fn[fn["feature_group"] == "DNA_shape_DNAshapeR"]["feature_name"].values
    assert len(kmer_cols) == EXPECTED_KMER_FEATURES, f"expected {EXPECTED_KMER_FEATURES} kmer3/4/5 features, got {len(kmer_cols)}"
    assert len(shape_cols) == EXPECTED_SHAPE_FEATURES, f"expected {EXPECTED_SHAPE_FEATURES} DNA shape features, got {len(shape_cols)}"

    Xk = X[train_idx][:, kmer_cols].astype(np.float64)
    mean = Xk.mean(axis=0)
    std = Xk.std(axis=0)
    std[std == 0] = 1.0
    Xk_z = (Xk - mean) / std
    design = np.hstack([np.ones((Xk_z.shape[0], 1)), Xk_z])

    XtX = design.T @ design
    lam = RIDGE_REL_LAMBDA * np.trace(XtX) / XtX.shape[0]
    XtX_reg = XtX + lam * np.eye(XtX.shape[0])
    XtX_inv = np.linalg.inv(XtX_reg)

    Y = X[train_idx][:, shape_cols].astype(np.float64)
    beta = XtX_inv @ (design.T @ Y)
    Y_pred = design @ beta
    resid = Y - Y_pred
    ss_res = np.sum(resid ** 2, axis=0)
    y_centered = Y - Y.mean(axis=0, keepdims=True)
    ss_tot = np.sum(y_centered ** 2, axis=0)
    r2 = 1 - ss_res / ss_tot

    types = [classify_shape_feature(n) for n in shape_names]
    per_feature = pd.DataFrame({
        "shape_feature": shape_names,
        "feature_type": types,
        "r2_from_kmer345_train": r2,
    }).sort_values("r2_from_kmer345_train", ascending=False)
    per_feature.to_csv(OUTDIR / "shape_kmer_r2_per_feature.tsv", sep="\t", index=False)

    summary = per_feature.groupby("feature_type")["r2_from_kmer345_train"].agg(
        n="count", mean="mean", median="median", min="min", max="max"
    ).reset_index()
    summary.to_csv(OUTDIR / "shape_kmer_r2_summary_by_type.tsv", sep="\t", index=False)

    metadata = {
        "n_train_rows_strict500": int(len(train_idx)),
        "n_kmer345_predictors": int(len(kmer_cols)),
        "n_shape_targets": int(len(shape_cols)),
        "regression": "multivariate OLS, standardized kmer3/4/5 predictors + intercept, ridge_rel_lambda for conditioning only",
        "ridge_rel_lambda": RIDGE_REL_LAMBDA,
        "overall_mean_r2": float(r2.mean()),
        "overall_median_r2": float(np.median(r2)),
        "frac_r2_gt_0.9": float((r2 > 0.9).mean()),
        "frac_r2_gt_0.5": float((r2 > 0.5).mean()),
        "inputs": {
            "matrix": str(MATRIX_NPZ),
            "feature_names": str(FEATURE_NAMES_TSV),
            "frozen_ids": str(FROZEN_IDS_TSV),
        },
        "python": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    with open(OUTDIR / "run_metadata.json", "w") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)

    print("SHAPE_KMER_OVERLAP_DONE")
    print(summary.to_string(index=False))
    print()
    print("Top 10 highest R2 (most redundant with kmer345):")
    print(per_feature.head(10).to_string(index=False))
    print()
    print("Bottom 10 lowest R2 (least redundant / most orthogonal):")
    print(per_feature.tail(10).to_string(index=False))


if __name__ == "__main__":
    main()
