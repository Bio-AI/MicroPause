#!/usr/bin/env python3
"""P0 validity controls: five cheap RF re-trainings on the FROZEN strict500
feature matrix (no BAM reprocessing, no re-clustering). Each variant reuses
the exact frozen train/val/test split (block50kb_seed42_strict500_frozen,
N=69,726: Train 49,065 / Val 10,196 / Test 10,465) and the exact RF
hyperparameters used for the formal model
(model_rf/full_feature_rf_v2_dnashape_seed42_strict500), so every number
produced here is directly comparable to the formal AUROC=0.8685 baseline.

Variants (gap checklist items 1, 3, 5, 6):
  A. kmer345_only    -- 1344 features (kmer3+kmer4+kmer5 only). Re-establishes
                        the previously-deleted k-mer-only control number.
  B. no_dnashape      -- 1602 features (all groups except DNA_shape_DNAshapeR).
                        Re-establishes the previously-deleted shape-removed
                        control number (should match the leave-one-group-out
                        ablation's "removed=DNA shape" row as a consistency
                        check: both procedures remove the same 225 columns).
  C. shape_only       -- 225 features (DNA_shape_DNAshapeR only). New: tests
                        whether shape features alone recover most of the
                        formal AUROC, informing the shape/kmer redundancy
                        question from a performance angle (complements the
                        R^2 information-overlap analysis, which is purely
                        input-space).
  D. gc_only_baseline -- 15 features (GC_composition only). Tests whether the
                        stratified negative-matching design leaves a residual,
                        exploitable GC confound. Expected: only marginally
                        above chance (0.5) if matching worked.
  E. label_shuffle    -- full 1827 features, but TRAIN-split labels randomly
                        permuted (fixed seed, independent of WORKFLOW_SEED)
                        before fitting; val/test labels are NOT shuffled and
                        are used only to evaluate the shuffled-label model.
                        Expected: test AUROC collapses to ~0.5 if there is no
                        leakage; a result well above 0.5 would indicate the
                        strict500 split does not actually block information
                        flow between splits.

Also records out-of-bag (OOB) score for the formal-config full-feature RF
retrained here (variant "full_oob_check", 1827 features, identical to the
formal model) alongside its train/val/test AUROC, to give an overfitting
diagnostic that the formal training run did not record (it did not set
oob_score=True). This retrains rather than reuses the saved formal model
object because oob_score can only be computed at fit time.

Inputs (frozen main line, read-only):
  results/model_input/shared_summit_201bp_stratified_all_negative_v1/
    features/full_feature_rf_v2_dnashape/{ecoli_full_feature_rf_v2_dnashape_matrix.npz, feature_names.tsv}
    splits/block50kb_seed42_strict500_frozen/strict500_retained_window_ids.tsv

Output:
  results/model_rf/validity_controls_seed42_strict500/<variant>/
    metrics.tsv, predictions_all_splits.tsv (test split only, to keep file
    size small across 6 variants), run_metadata.json
  results/model_rf/validity_controls_seed42_strict500/all_variants_summary.tsv
"""

import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

SEED = 42
LABEL_SHUFFLE_SEED = 20260728  # distinct from WORKFLOW_SEED=42, documented explicitly
BASE = Path("/data/szhao_data/03_Bacterial")
R = BASE / "results"
DATASET_DIR = R / "model_input/shared_summit_201bp_stratified_all_negative_v1"
FEATURE_DIR = DATASET_DIR / "features/full_feature_rf_v2_dnashape"
MATRIX_NPZ = FEATURE_DIR / "ecoli_full_feature_rf_v2_dnashape_matrix.npz"
FEATURE_NAMES_TSV = FEATURE_DIR / "feature_names.tsv"
ROW_METADATA_TSV = FEATURE_DIR / "row_metadata.tsv"
FROZEN_IDS_TSV = DATASET_DIR / "splits/block50kb_seed42_strict500_frozen/strict500_retained_window_ids.tsv"

OUTDIR = R / "model_rf/validity_controls_seed42_strict500"
OUTDIR.mkdir(parents=True, exist_ok=True)

EXPECTED_ROWS = 70240
EXPECTED_FROZEN_ROWS = 69726
EXPECTED_SPLIT_COUNTS = {"train": 49065, "val": 10196, "test": 10465}

RF_PARAMS = {
    "n_estimators": 500,
    "random_state": SEED,
    "n_jobs": -1,
    "max_features": "sqrt",
    "bootstrap": True,
    "criterion": "gini",
    "min_samples_leaf": 1,
    "class_weight": None,
}


def metric_row(split_name, y_true, score):
    return {
        "split": split_name,
        "n": int(len(y_true)),
        "positive": int(np.sum(y_true == 1)),
        "negative": int(np.sum(y_true == 0)),
        "auroc": float(roc_auc_score(y_true, score)),
        "auprc": float(average_precision_score(y_true, score)),
    }


def run_variant(name, X_variant, y_train_fit, y_all, train_idx, val_idx, test_idx, rm,
                 rf_params=None, oob=False):
    variant_dir = OUTDIR / name
    variant_dir.mkdir(parents=True, exist_ok=True)
    params = dict(rf_params or RF_PARAMS)
    if oob:
        params["oob_score"] = True
    clf = RandomForestClassifier(**params)
    print(f"[{name}] fitting: n_features={X_variant.shape[1]} n_train={len(train_idx)}", flush=True)
    clf.fit(X_variant[train_idx], y_train_fit)

    metrics = []
    scores_by_split = {}
    for split_name, idx, y_eval in [("train", train_idx, y_all[train_idx]),
                                     ("val", val_idx, y_all[val_idx]),
                                     ("test", test_idx, y_all[test_idx])]:
        score = clf.predict_proba(X_variant[idx])[:, 1]
        scores_by_split[split_name] = score
        metrics.append(metric_row(split_name, y_eval, score))
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(variant_dir / "metrics.tsv", sep="\t", index=False)

    test_score = scores_by_split["test"]
    pred_rows = []
    for local_i, row_i in enumerate(test_idx):
        pred_rows.append({
            "row_index": int(row_i),
            "window_id": rm.loc[row_i, "window_id"],
            "y_true": int(y_all[row_i]),
            "score": float(test_score[local_i]),
            "genomic_block_id": rm.loc[row_i, "genomic_block_id"],
        })
    pd.DataFrame(pred_rows).to_csv(variant_dir / "predictions_test_split.tsv", sep="\t", index=False)

    meta = {
        "variant": name,
        "n_features": int(X_variant.shape[1]),
        "rf_params": params,
        "oob_score": float(clf.oob_score_) if oob else None,
    }
    with open(variant_dir / "run_metadata.json", "w") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)

    test_row = metrics_df[metrics_df["split"] == "test"].iloc[0]
    train_row = metrics_df[metrics_df["split"] == "train"].iloc[0]
    print(f"[{name}] train_auroc={train_row['auroc']:.5f} test_auroc={test_row['auroc']:.5f} "
          f"test_auprc={test_row['auprc']:.5f}" + (f" oob_score={clf.oob_score_:.5f}" if oob else ""),
          flush=True)
    return {
        "variant": name,
        "n_features": int(X_variant.shape[1]),
        "train_auroc": float(train_row["auroc"]),
        "val_auroc": float(metrics_df[metrics_df["split"] == "val"]["auroc"].iloc[0]),
        "test_auroc": float(test_row["auroc"]),
        "test_auprc": float(test_row["auprc"]),
        "oob_score": float(clf.oob_score_) if oob else np.nan,
    }


def main():
    matrix = np.load(MATRIX_NPZ, allow_pickle=True)
    X = matrix["X"]
    y_all_raw = matrix["y"].astype(np.int8)

    fn = pd.read_csv(FEATURE_NAMES_TSV, sep="\t").sort_values("feature_index").reset_index(drop=True)
    assert (fn["feature_name"].values == matrix["feature_names"].astype(str)).all()
    assert X.shape[0] == EXPECTED_ROWS

    rm = pd.read_csv(ROW_METADATA_TSV, sep="\t")
    assert (rm["row_index"].values == np.arange(len(rm))).all()

    ids = pd.read_csv(FROZEN_IDS_TSV, sep="\t")
    assert len(ids) == EXPECTED_FROZEN_ROWS
    row_to_split = dict(zip(ids["original_row_index"], ids["split"]))
    split_final = np.array([row_to_split.get(i, "excluded") for i in range(EXPECTED_ROWS)])
    for s, expected_n in EXPECTED_SPLIT_COUNTS.items():
        actual_n = int((split_final == s).sum())
        assert actual_n == expected_n, f"split {s}: expected {expected_n}, got {actual_n}"

    train_idx = np.where(split_final == "train")[0]
    val_idx = np.where(split_final == "val")[0]
    test_idx = np.where(split_final == "test")[0]
    y_all = y_all_raw

    group_cols = {g: fn[fn["feature_group"] == g]["feature_index"].values for g in fn["feature_group"].unique()}
    kmer_cols = np.concatenate([group_cols["kmer3"], group_cols["kmer4"], group_cols["kmer5"]])
    shape_cols = group_cols["DNA_shape_DNAshapeR"]
    gc_cols = group_cols["GC_composition"]
    all_cols = np.arange(X.shape[1])
    no_shape_cols = np.setdiff1d(all_cols, shape_cols)

    results = []

    # A. kmer345_only
    results.append(run_variant("kmer345_only", X[:, kmer_cols], y_all[train_idx], y_all,
                                train_idx, val_idx, test_idx, rm))

    # B. no_dnashape
    results.append(run_variant("no_dnashape", X[:, no_shape_cols], y_all[train_idx], y_all,
                                train_idx, val_idx, test_idx, rm))

    # C. shape_only
    results.append(run_variant("shape_only", X[:, shape_cols], y_all[train_idx], y_all,
                                train_idx, val_idx, test_idx, rm))

    # D. gc_only_baseline
    results.append(run_variant("gc_only_baseline", X[:, gc_cols], y_all[train_idx], y_all,
                                train_idx, val_idx, test_idx, rm))

    # E. label_shuffle (full feature set, train labels permuted)
    rng = np.random.default_rng(LABEL_SHUFFLE_SEED)
    y_train_shuffled = y_all[train_idx].copy()
    rng.shuffle(y_train_shuffled)
    results.append(run_variant("label_shuffle_full_features", X, y_train_shuffled, y_all,
                                train_idx, val_idx, test_idx, rm))

    # full_oob_check: identical config to formal model, but with oob_score=True
    results.append(run_variant("full_oob_check", X, y_all[train_idx], y_all,
                                train_idx, val_idx, test_idx, rm, oob=True))

    summary_df = pd.DataFrame(results)
    summary_df.to_csv(OUTDIR / "all_variants_summary.tsv", sep="\t", index=False)

    metadata = {
        "seed": SEED,
        "label_shuffle_seed": LABEL_SHUFFLE_SEED,
        "rf_params_base": RF_PARAMS,
        "split_counts": EXPECTED_SPLIT_COUNTS,
        "formal_baseline_test_auroc_full_1827_features": 0.8684576244874851,
        "inputs": {
            "matrix": str(MATRIX_NPZ),
            "feature_names": str(FEATURE_NAMES_TSV),
            "row_metadata": str(ROW_METADATA_TSV),
            "frozen_ids": str(FROZEN_IDS_TSV),
        },
        "python": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sklearn_version": __import__("sklearn").__version__,
    }
    with open(OUTDIR / "run_metadata.json", "w") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)

    print("RF_VALIDITY_CONTROLS_ALL_DONE", flush=True)
    print(summary_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
