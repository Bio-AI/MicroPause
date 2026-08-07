#!/usr/bin/env python3
"""P0 validity control (gap checklist item 4): coverage-matched RF control.

The formal RF (full_feature_rf_v2_dnashape_seed42_strict500) only has
positional_nucleotide one-hot features for -29..+10 relative to the window
center (40 of 201 positions). The CNN sees the FULL 201bp sequence. This
confounds "CNN > RF" with "RF's positional features cover ~20% of the window
while CNN covers 100%". This script trains an otherwise-identical RF (same
hyperparameters, same strict500 train/val/test split, same random_state) but
REPLACES the 160-dim positional_nucleotide block with a full 201bp x 4
one-hot encoding (804 features) built directly from the window `sequence`
column in the frozen matched-pairs table, keeping every other feature group
(kmer3/4/5, DNA shape, G4, RNA-DNA hybrid, stacking energy, GC composition,
RNA hairpin MFE) exactly as in the frozen matrix. This isolates how much of
the RF/CNN gap is attributable to positional coverage vs. architecture.

Inputs (frozen main line, read-only):
  results/model_input/shared_summit_201bp_stratified_all_negative_v1/
    features/full_feature_rf_v2_dnashape/{ecoli_full_feature_rf_v2_dnashape_matrix.npz,
                                           feature_names.tsv, row_metadata.tsv}
    ecoli_shared_summit_posneg201_matched.tsv  (source of `sequence` column)
    splits/block50kb_seed42_strict500_frozen/strict500_retained_window_ids.tsv

Output:
  results/model_rf/full_feature_rf_v2_full201_positional_seed42_strict500/
    metrics.tsv, predictions_all_splits.tsv, run_metadata.json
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
BASE = Path("/data/szhao_data/03_Bacterial")
R = BASE / "results"
DATASET_DIR = R / "model_input/shared_summit_201bp_stratified_all_negative_v1"
FEATURE_DIR = DATASET_DIR / "features/full_feature_rf_v2_dnashape"
MATRIX_NPZ = FEATURE_DIR / "ecoli_full_feature_rf_v2_dnashape_matrix.npz"
FEATURE_NAMES_TSV = FEATURE_DIR / "feature_names.tsv"
ROW_METADATA_TSV = FEATURE_DIR / "row_metadata.tsv"
MATCHED_TSV = DATASET_DIR / "ecoli_shared_summit_posneg201_matched.tsv"
FROZEN_IDS_TSV = DATASET_DIR / "splits/block50kb_seed42_strict500_frozen/strict500_retained_window_ids.tsv"

OUTDIR = R / "model_rf/full_feature_rf_v2_full201_positional_seed42_strict500"
OUTDIR.mkdir(parents=True, exist_ok=True)

EXPECTED_ROWS = 70240
EXPECTED_FROZEN_ROWS = 69726
EXPECTED_SPLIT_COUNTS = {"train": 49065, "val": 10196, "test": 10465}
WINDOW_LEN = 201
BASES = ["A", "C", "G", "T"]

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


def one_hot_full201(sequences):
    n = len(sequences)
    out = np.zeros((n, WINDOW_LEN * 4), dtype=np.float32)
    base_to_col = {b: i for i, b in enumerate(BASES)}
    for row_i, seq in enumerate(sequences):
        assert len(seq) == WINDOW_LEN, f"row {row_i} sequence length {len(seq)} != {WINDOW_LEN}"
        for pos, ch in enumerate(seq):
            col = base_to_col.get(ch)
            if col is not None:
                out[row_i, pos * 4 + col] = 1.0
    return out


def metric_row(split_name, y_true, score):
    return {
        "split": split_name,
        "n": int(len(y_true)),
        "positive": int(np.sum(y_true == 1)),
        "negative": int(np.sum(y_true == 0)),
        "auroc": float(roc_auc_score(y_true, score)),
        "auprc": float(average_precision_score(y_true, score)),
    }


def main():
    matrix = np.load(MATRIX_NPZ, allow_pickle=True)
    X = matrix["X"]
    y_all = matrix["y"].astype(np.int8)
    split_all = matrix["split"].astype(str)

    fn = pd.read_csv(FEATURE_NAMES_TSV, sep="\t").sort_values("feature_index").reset_index(drop=True)
    assert (fn["feature_name"].values == matrix["feature_names"].astype(str)).all()
    assert X.shape[0] == EXPECTED_ROWS

    non_positional_cols = fn[fn["feature_group"] != "positional_nucleotide"]["feature_index"].values
    non_positional_names = fn[fn["feature_group"] != "positional_nucleotide"]["feature_name"].values
    X_non_positional = X[:, non_positional_cols]

    rm = pd.read_csv(ROW_METADATA_TSV, sep="\t")
    assert (rm["row_index"].values == np.arange(len(rm))).all()
    mt = pd.read_csv(MATCHED_TSV, sep="\t", usecols=["window_id", "sequence"])
    merged = rm.merge(mt, on="window_id", how="left")
    assert merged["sequence"].isna().sum() == 0, "missing sequence for some window_id"
    assert (merged["sequence"].str.len() == WINDOW_LEN).all()

    X_full201 = one_hot_full201(merged["sequence"].values)
    full201_names = [f"full201_pos{pos}_{b}" for pos in range(WINDOW_LEN) for b in BASES]

    X_new = np.hstack([X_non_positional, X_full201])
    feature_names_new = list(non_positional_names) + full201_names

    ids = pd.read_csv(FROZEN_IDS_TSV, sep="\t")
    assert len(ids) == EXPECTED_FROZEN_ROWS
    row_to_split = dict(zip(ids["original_row_index"], ids["split"]))
    keep = np.array([i in row_to_split for i in range(EXPECTED_ROWS)])
    split_final = np.array([row_to_split.get(i, "excluded") for i in range(EXPECTED_ROWS)])

    for s, expected_n in EXPECTED_SPLIT_COUNTS.items():
        actual_n = int((split_final == s).sum())
        assert actual_n == expected_n, f"split {s}: expected {expected_n}, got {actual_n}"

    train_idx = np.where(split_final == "train")[0]
    val_idx = np.where(split_final == "val")[0]
    test_idx = np.where(split_final == "test")[0]

    clf = RandomForestClassifier(**RF_PARAMS)
    print("RF_FULL201_POSITIONAL_CONTROL_START", flush=True)
    print(f"n_features_total\t{X_new.shape[1]}", flush=True)
    print(f"n_features_non_positional\t{X_non_positional.shape[1]}", flush=True)
    print(f"n_features_full201_onehot\t{X_full201.shape[1]}", flush=True)
    print(f"train_rows\t{len(train_idx)}\tval_rows\t{len(val_idx)}\ttest_rows\t{len(test_idx)}", flush=True)

    clf.fit(X_new[train_idx], y_all[train_idx])

    metrics = []
    scores_by_split = {}
    for split_name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        score = clf.predict_proba(X_new[idx])[:, 1]
        scores_by_split[split_name] = score
        metrics.append(metric_row(split_name, y_all[idx], score))
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(OUTDIR / "metrics.tsv", sep="\t", index=False)
    print(metrics_df.to_string(index=False), flush=True)

    prediction_rows = []
    for split_name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        score = scores_by_split[split_name]
        for local_i, row_i in enumerate(idx):
            prediction_rows.append({
                "row_index": int(row_i),
                "window_id": rm.loc[row_i, "window_id"],
                "split": split_name,
                "y_true": int(y_all[row_i]),
                "rf_full201_score": float(score[local_i]),
                "genomic_block_id": rm.loc[row_i, "genomic_block_id"],
            })
    pd.DataFrame(prediction_rows).to_csv(OUTDIR / "predictions_all_splits.tsv", sep="\t", index=False)

    joblib.dump(clf, OUTDIR / "random_forest_model.joblib", compress=3)

    metadata = {
        "seed": SEED,
        "rf_params": RF_PARAMS,
        "n_features_total": int(X_new.shape[1]),
        "n_features_non_positional_from_frozen_matrix": int(X_non_positional.shape[1]),
        "n_features_full201_onehot_replacing_positional_nucleotide": int(X_full201.shape[1]),
        "rows_kept": int(keep.sum()),
        "split_counts": {k: int((split_final == k).sum()) for k in ["train", "val", "test"]},
        "inputs": {
            "matrix": str(MATRIX_NPZ),
            "feature_names": str(FEATURE_NAMES_TSV),
            "row_metadata": str(ROW_METADATA_TSV),
            "matched_tsv_for_sequence": str(MATCHED_TSV),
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

    print("RF_FULL201_POSITIONAL_CONTROL_DONE", flush=True)


if __name__ == "__main__":
    main()
