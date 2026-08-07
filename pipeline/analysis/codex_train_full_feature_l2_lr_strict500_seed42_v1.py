#!/usr/bin/env python3

import csv
import hashlib
import json
import os
import platform
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


BASE = Path("/data/szhao_data/03_Bacterial")
DATASET_DIR = (
    BASE
    / "results/model_input/shared_summit_201bp_stratified_all_negative_v1"
)
FEATURE_DIR = DATASET_DIR / "features/full_feature_rf_v2_dnashape"
MATRIX_NPZ = FEATURE_DIR / "ecoli_full_feature_rf_v2_dnashape_matrix.npz"
ROW_METADATA_TSV = FEATURE_DIR / "row_metadata.tsv"
FEATURE_NAMES_TSV = FEATURE_DIR / "feature_names.tsv"
FROZEN_DIR = DATASET_DIR / "splits/block50kb_seed42_strict500_frozen"
FROZEN_IDS_TSV = FROZEN_DIR / "strict500_retained_window_ids.tsv"
FREEZE_MANIFEST_JSON = FROZEN_DIR / "freeze_manifest.json"

OUTDIR = BASE / "results/model_lr/full_feature_l2_strict500_seed42_v1"
SCALER_PATH = OUTDIR / "standard_scaler.joblib"
MODEL_PATH = OUTDIR / "logistic_regression_model.joblib"
GRID_PATH = OUTDIR / "c_grid_validation.tsv"
METRICS_PATH = OUTDIR / "metrics.tsv"
PREDICTIONS_PATH = OUTDIR / "predictions_all_splits.tsv"
COEFFICIENTS_PATH = OUTDIR / "standardized_coefficients.tsv"
GROUP_COEFFICIENTS_PATH = OUTDIR / "coefficient_group_summary.tsv"
METADATA_PATH = OUTDIR / "run_metadata.json"
COMPLETE_FLAG = OUTDIR / "TRAINING_COMPLETE"

WORKFLOW_SEED = 42
C_VALUES = (0.001, 0.01, 0.1, 1.0, 10.0)
SOLVER = "lbfgs"
MAX_ITER = 2000
TOL = 1e-4
EXPECTED_ROWS = 70240
EXPECTED_FEATURES = 1827
EXPECTED_FROZEN_ROWS = 69726
EXPECTED_SPLIT_COUNTS = {"train": 49065, "val": 10196, "test": 10465}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_tsv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def atomic_write_tsv(path, rows, fieldnames):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            delimiter="\t",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def atomic_write_json(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def atomic_joblib_dump(payload, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(payload, tmp)
    os.replace(tmp, path)


def metric_row(split_name, y_true, score):
    prediction = (score >= 0.5).astype(np.int8)
    return {
        "split": split_name,
        "n": int(len(y_true)),
        "positive": int(np.sum(y_true == 1)),
        "negative": int(np.sum(y_true == 0)),
        "auroc": float(roc_auc_score(y_true, score)),
        "auprc": float(average_precision_score(y_true, score)),
        "accuracy_0.5": float(accuracy_score(y_true, prediction)),
        "f1_0.5": float(f1_score(y_true, prediction)),
    }


def validate_inputs():
    required_paths = (
        MATRIX_NPZ,
        ROW_METADATA_TSV,
        FEATURE_NAMES_TSV,
        FROZEN_IDS_TSV,
        FREEZE_MANIFEST_JSON,
    )
    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    matrix = np.load(MATRIX_NPZ, allow_pickle=True)
    x = matrix["X"]
    y = matrix["y"].astype(np.int8)
    split = matrix["split"].astype(str)
    matrix_feature_names = matrix["feature_names"].astype(str)
    row_metadata = read_tsv(ROW_METADATA_TSV)
    feature_rows = read_tsv(FEATURE_NAMES_TSV)
    frozen_rows = read_tsv(FROZEN_IDS_TSV)

    if x.shape != (EXPECTED_ROWS, EXPECTED_FEATURES):
        raise RuntimeError(f"Unexpected matrix shape: {x.shape}")
    if len(y) != EXPECTED_ROWS or len(split) != EXPECTED_ROWS:
        raise RuntimeError("Matrix labels/splits do not align with X")
    if len(row_metadata) != EXPECTED_ROWS:
        raise RuntimeError("Row metadata length does not align with X")
    if len(feature_rows) != EXPECTED_FEATURES:
        raise RuntimeError("Feature metadata length does not align with X")
    if len(frozen_rows) != EXPECTED_FROZEN_ROWS:
        raise RuntimeError("Frozen ID count changed")
    if not np.isfinite(x).all():
        raise RuntimeError("Feature matrix contains NaN or infinite values")

    feature_rows.sort(key=lambda row: int(row["feature_index"]))
    feature_names = np.asarray(
        [row["feature_name"] for row in feature_rows],
        dtype=str,
    )
    feature_groups = np.asarray(
        [row["feature_group"] for row in feature_rows],
        dtype=str,
    )
    if not np.array_equal(matrix_feature_names, feature_names):
        raise RuntimeError("Feature names differ between NPZ and TSV")

    frozen_indices = np.asarray(
        [int(row["original_row_index"]) for row in frozen_rows],
        dtype=np.int64,
    )
    if len(np.unique(frozen_indices)) != EXPECTED_FROZEN_ROWS:
        raise RuntimeError("Frozen row indices are not unique")
    if frozen_indices.min() < 0 or frozen_indices.max() >= EXPECTED_ROWS:
        raise RuntimeError("Frozen row index is outside matrix bounds")

    metadata_ids = np.asarray(
        [row_metadata[index]["window_id"] for index in frozen_indices],
        dtype=str,
    )
    frozen_ids = np.asarray(
        [row["window_id"] for row in frozen_rows],
        dtype=str,
    )
    if not np.array_equal(metadata_ids, frozen_ids):
        raise RuntimeError("Frozen IDs do not align with matrix row metadata")

    frozen_labels = np.asarray(
        [int(row["y_binary"]) for row in frozen_rows],
        dtype=np.int8,
    )
    frozen_splits = np.asarray(
        [row["split"] for row in frozen_rows],
        dtype=str,
    )
    if not np.array_equal(y[frozen_indices], frozen_labels):
        raise RuntimeError("Frozen labels do not align with matrix labels")
    if not np.array_equal(split[frozen_indices], frozen_splits):
        raise RuntimeError("Frozen splits do not align with matrix splits")
    observed_split_counts = {
        split_name: int(np.sum(frozen_splits == split_name))
        for split_name in ("train", "val", "test")
    }
    if observed_split_counts != EXPECTED_SPLIT_COUNTS:
        raise RuntimeError(f"Frozen split counts changed: {observed_split_counts}")

    with open(FREEZE_MANIFEST_JSON) as handle:
        freeze_manifest = json.load(handle)
    expected_hash = freeze_manifest["frozen_files"][str(FROZEN_IDS_TSV)]
    if sha256_file(FROZEN_IDS_TSV) != expected_hash:
        raise RuntimeError("Frozen ID SHA256 differs from freeze manifest")

    print("LR_INPUT_VALIDATED", flush=True)
    print(f"matrix_shape\t{x.shape}", flush=True)
    print(f"frozen_rows\t{len(frozen_rows)}", flush=True)
    print(f"features\t{len(feature_names)}", flush=True)
    print(f"frozen_ids_sha256\t{expected_hash}", flush=True)
    return (
        x,
        y,
        split,
        row_metadata,
        feature_names,
        feature_groups,
        frozen_indices,
        freeze_manifest,
    )


def main():
    if COMPLETE_FLAG.exists():
        print(f"LR already complete: {COMPLETE_FLAG}", flush=True)
        return
    OUTDIR.mkdir(parents=True, exist_ok=True)

    (
        x,
        y,
        split,
        row_metadata,
        feature_names,
        feature_groups,
        frozen_indices,
        freeze_manifest,
    ) = validate_inputs()

    strict_split = split[frozen_indices]
    indices = {
        split_name: frozen_indices[strict_split == split_name]
        for split_name in ("train", "val", "test")
    }
    y_by_split = {
        split_name: y[row_indices]
        for split_name, row_indices in indices.items()
    }

    print("LR_SCALER_FIT_TRAIN_ONLY", flush=True)
    scaler = StandardScaler(copy=True)
    x_train = scaler.fit_transform(x[indices["train"]])
    x_val = scaler.transform(x[indices["val"]])
    x_test = scaler.transform(x[indices["test"]])
    x_scaled = {"train": x_train, "val": x_val, "test": x_test}

    if not all(np.isfinite(values).all() for values in x_scaled.values()):
        raise RuntimeError("Scaled feature matrix contains non-finite values")
    zero_variance_features = int(np.sum(scaler.var_ == 0))
    atomic_joblib_dump(scaler, SCALER_PATH)

    print(f"zero_variance_features\t{zero_variance_features}", flush=True)
    print(f"solver\t{SOLVER}", flush=True)
    print(f"C_values\t{C_VALUES}", flush=True)
    print(f"selection_metric\tvalidation_auroc", flush=True)

    grid_rows = []
    candidate_models = {}
    for c_value in C_VALUES:
        model = LogisticRegression(
            penalty="l2",
            C=c_value,
            solver=SOLVER,
            max_iter=MAX_ITER,
            tol=TOL,
            fit_intercept=True,
            class_weight=None,
            random_state=WORKFLOW_SEED,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x_train, y_by_split["train"])
        convergence_messages = [
            str(item.message)
            for item in caught
            if issubclass(item.category, ConvergenceWarning)
        ]
        val_score = model.predict_proba(x_val)[:, 1]
        row = {
            "C": c_value,
            "val_auroc": float(
                roc_auc_score(y_by_split["val"], val_score)
            ),
            "val_auprc": float(
                average_precision_score(y_by_split["val"], val_score)
            ),
            "n_iter": int(model.n_iter_[0]),
            "max_iter": MAX_ITER,
            "converged": len(convergence_messages) == 0,
            "convergence_warning": " | ".join(convergence_messages),
        }
        grid_rows.append(row)
        candidate_models[c_value] = model
        atomic_write_tsv(
            GRID_PATH,
            grid_rows,
            [
                "C",
                "val_auroc",
                "val_auprc",
                "n_iter",
                "max_iter",
                "converged",
                "convergence_warning",
            ],
        )
        print(
            f"C_RESULT\tC={c_value}\tval_auroc={row['val_auroc']:.6f}"
            f"\tval_auprc={row['val_auprc']:.6f}"
            f"\tn_iter={row['n_iter']}\tconverged={row['converged']}",
            flush=True,
        )

    best_row = max(
        grid_rows,
        key=lambda row: (
            row["val_auroc"],
            row["val_auprc"],
            -row["C"],
        ),
    )
    best_c = float(best_row["C"])
    best_model = candidate_models[best_c]
    atomic_joblib_dump(best_model, MODEL_PATH)

    metrics = []
    scores_by_split = {}
    for split_name in ("train", "val", "test"):
        score = best_model.predict_proba(x_scaled[split_name])[:, 1]
        scores_by_split[split_name] = score
        metrics.append(
            metric_row(split_name, y_by_split[split_name], score)
        )
    atomic_write_tsv(
        METRICS_PATH,
        metrics,
        [
            "split",
            "n",
            "positive",
            "negative",
            "auroc",
            "auprc",
            "accuracy_0.5",
            "f1_0.5",
        ],
    )

    prediction_rows = []
    for split_name in ("train", "val", "test"):
        row_indices = indices[split_name]
        scores = scores_by_split[split_name]
        for local_index, row_index in enumerate(row_indices):
            metadata = row_metadata[int(row_index)]
            prediction_rows.append(
                {
                    "row_index": int(row_index),
                    "window_id": metadata["window_id"],
                    "split": split_name,
                    "y_true": int(y[row_index]),
                    "lr_score": float(scores[local_index]),
                    "chrom": metadata["chrom"],
                    "start": metadata["start"],
                    "end": metadata["end"],
                    "center_1based": metadata["center_1based"],
                    "genomic_block_id": metadata["genomic_block_id"],
                }
            )
    atomic_write_tsv(
        PREDICTIONS_PATH,
        prediction_rows,
        [
            "row_index",
            "window_id",
            "split",
            "y_true",
            "lr_score",
            "chrom",
            "start",
            "end",
            "center_1based",
            "genomic_block_id",
        ],
    )

    coefficients = best_model.coef_[0].astype(np.float64)
    coefficient_rows = []
    order = np.argsort(-np.abs(coefficients))
    rank_by_index = np.empty(len(order), dtype=np.int64)
    rank_by_index[order] = np.arange(1, len(order) + 1)
    for feature_index, coefficient in enumerate(coefficients):
        coefficient_rows.append(
            {
                "feature_index": feature_index,
                "feature_name": feature_names[feature_index],
                "feature_group": feature_groups[feature_index],
                "standardized_coefficient": float(coefficient),
                "absolute_standardized_coefficient": float(abs(coefficient)),
                "absolute_rank": int(rank_by_index[feature_index]),
                "train_mean": float(scaler.mean_[feature_index]),
                "train_scale": float(scaler.scale_[feature_index]),
                "zero_variance": bool(scaler.var_[feature_index] == 0),
            }
        )
    coefficient_rows.sort(key=lambda row: row["absolute_rank"])
    atomic_write_tsv(
        COEFFICIENTS_PATH,
        coefficient_rows,
        [
            "feature_index",
            "feature_name",
            "feature_group",
            "standardized_coefficient",
            "absolute_standardized_coefficient",
            "absolute_rank",
            "train_mean",
            "train_scale",
            "zero_variance",
        ],
    )

    group_rows = []
    for group_name in sorted(set(feature_groups)):
        group_coefficients = np.abs(
            coefficients[feature_groups == group_name]
        )
        group_rows.append(
            {
                "feature_group": group_name,
                "n_features": int(len(group_coefficients)),
                "sum_absolute_coefficient": float(
                    np.sum(group_coefficients)
                ),
                "mean_absolute_coefficient": float(
                    np.mean(group_coefficients)
                ),
                "max_absolute_coefficient": float(
                    np.max(group_coefficients)
                ),
            }
        )
    group_rows.sort(
        key=lambda row: row["sum_absolute_coefficient"],
        reverse=True,
    )
    atomic_write_tsv(
        GROUP_COEFFICIENTS_PATH,
        group_rows,
        [
            "feature_group",
            "n_features",
            "sum_absolute_coefficient",
            "mean_absolute_coefficient",
            "max_absolute_coefficient",
        ],
    )

    metadata = {
        "model": "L2 LogisticRegression",
        "solver": SOLVER,
        "penalty": "l2",
        "workflow_seed": WORKFLOW_SEED,
        "random_state": WORKFLOW_SEED,
        "C_grid": list(C_VALUES),
        "selection_split": "val",
        "selection_metric": "auroc",
        "best_C": best_c,
        "best_validation_auroc": float(best_row["val_auroc"]),
        "best_validation_auprc": float(best_row["val_auprc"]),
        "max_iter": MAX_ITER,
        "tol": TOL,
        "class_weight": None,
        "fit_intercept": True,
        "intercept": float(best_model.intercept_[0]),
        "n_iter_best": int(best_model.n_iter_[0]),
        "best_model_converged": bool(best_row["converged"]),
        "scaler_fit_rows": "train_only",
        "test_used_for_scaling_or_selection": False,
        "rows_original": EXPECTED_ROWS,
        "rows_strict500": EXPECTED_FROZEN_ROWS,
        "features": EXPECTED_FEATURES,
        "split_counts": EXPECTED_SPLIT_COUNTS,
        "zero_variance_features": zero_variance_features,
        "matrix": str(MATRIX_NPZ),
        "row_metadata": str(ROW_METADATA_TSV),
        "feature_names": str(FEATURE_NAMES_TSV),
        "frozen_ids": str(FROZEN_IDS_TSV),
        "frozen_ids_sha256": sha256_file(FROZEN_IDS_TSV),
        "freeze_cross_split_min_center_distance_bp": freeze_manifest[
            "cross_split_min_center_distance_bp"
        ],
        "scaler": str(SCALER_PATH),
        "model_file": str(MODEL_PATH),
        "grid_file": str(GRID_PATH),
        "metrics_file": str(METRICS_PATH),
        "predictions_file": str(PREDICTIONS_PATH),
        "coefficients_file": str(COEFFICIENTS_PATH),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
    }
    atomic_write_json(METADATA_PATH, metadata)
    COMPLETE_FLAG.write_text("complete\n")

    print("FULL_FEATURE_L2_LR_DONE", flush=True)
    print(f"best_C\t{best_c}", flush=True)
    for row in metrics:
        print(
            f"METRIC\t{row['split']}\tn={row['n']}"
            f"\tauroc={row['auroc']:.6f}\tauprc={row['auprc']:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
