#!/usr/bin/env python3
"""Locked 10-group drop-one-group RF ablation for B. subtilis strict500 data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score


MATRIX = Path(
    "/data/szhao_data/03_Bacterial/species/bsubtilis/results/model_input/"
    "shared_summit_201bp_stratified_matched_negative_v1/features/"
    "full_feature_rf_v2_dnashape_strict500_frozen_v1/"
    "bsubtilis_full_feature_rf_v2_dnashape_strict500_frozen_matrix.npz"
)
FEATURE_NAMES = MATRIX.parent / "feature_names.tsv"
ROW_METADATA = MATRIX.parent / "row_metadata.tsv"
MODEL_DIR = Path(
    "/data/szhao_data/03_Bacterial/species/bsubtilis/results/model_rf/"
    "full_feature_rf_v2_dnashape_strict500_seed42_v1"
)
FULL_MODEL = MODEL_DIR / "random_forest_model.joblib"
FULL_METRICS = MODEL_DIR / "metrics.tsv"

EXPECTED_MATRIX_SHA256 = "68f12d7f90859ff478dcc61c359a5d5a5840750414c9cf9355a14ec106ce92c3"
EXPECTED_MODEL_SHA256 = "09488ecf59fc9677c5c47bb2d4e2f7a9dbaa8da00b061b5702c5b0527fe0d098"
EXPECTED_SPLITS = {"train": 31005, "val": 6594, "test": 6551}
EXPECTED_FEATURES = 1827
EXPECTED_ROWS = 44150
SEED = 42

GROUPS = [
    ("DNA_shape_DNAshapeR", "DNA shape", 225),
    ("positional_nucleotide", "Positional nucleotide", 160),
    ("stacking_energy", "Stacking energy", 21),
    ("RNA_DNA_hybrid_approx", "RNA-DNA hybrid", 24),
    ("RNA_hairpin_MFE", "RNA hairpin/MFE", 6),
    ("G4_features_python", "G4 features", 32),
    ("kmer5", "5-mer", 1024),
    ("kmer3", "3-mer", 64),
    ("kmer4", "4-mer", 256),
    ("GC_composition", "GC/composition", 15),
]

RF_PARAMS = {
    "n_estimators": 500,
    "random_state": SEED,
    "max_features": "sqrt",
    "bootstrap": True,
    "criterion": "gini",
    "min_samples_leaf": 1,
    "class_weight": None,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize_strings(values: np.ndarray) -> np.ndarray:
    if values.dtype.kind == "S":
        return np.char.decode(values, "utf-8")
    return values.astype(str)


def metrics(y_true: np.ndarray, score: np.ndarray) -> dict[str, float | int]:
    return {
        "n": int(y_true.size),
        "positive": int(y_true.sum()),
        "negative": int(y_true.size - y_true.sum()),
        "auroc": float(roc_auc_score(y_true, score)),
        "auprc": float(average_precision_score(y_true, score)),
    }


def positive_scores(model, x: np.ndarray) -> np.ndarray:
    classes = np.asarray(model.classes_)
    hits = np.flatnonzero(classes == 1)
    if hits.size != 1:
        raise RuntimeError(f"Expected binary class 1 exactly once; classes={classes.tolist()}")
    return model.predict_proba(x)[:, int(hits[0])]


def write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def validate_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    for path in (MATRIX, FEATURE_NAMES, ROW_METADATA, FULL_MODEL, FULL_METRICS):
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"Required regular, non-symlink input missing: {path}")
    if sha256(MATRIX) != EXPECTED_MATRIX_SHA256:
        raise RuntimeError("Frozen matrix SHA256 mismatch")
    if sha256(FULL_MODEL) != EXPECTED_MODEL_SHA256:
        raise RuntimeError("Full RF model SHA256 mismatch")

    with np.load(MATRIX, allow_pickle=True) as z:
        missing = {"X", "y", "split"} - set(z.files)
        if missing:
            raise RuntimeError(f"Matrix missing keys: {sorted(missing)}")
        x = np.asarray(z["X"], dtype=np.float32)
        y = np.asarray(z["y"], dtype=np.int8).reshape(-1)
        split = normalize_strings(np.asarray(z["split"]).reshape(-1))

    feature_df = pd.read_csv(FEATURE_NAMES, sep="\t")
    row_df = pd.read_csv(ROW_METADATA, sep="\t")
    if x.shape != (EXPECTED_ROWS, EXPECTED_FEATURES):
        raise RuntimeError(f"Unexpected X shape: {x.shape}")
    if y.shape[0] != EXPECTED_ROWS or split.shape[0] != EXPECTED_ROWS:
        raise RuntimeError("Matrix row arrays are not aligned")
    if not np.isfinite(x).all() or not set(np.unique(y)).issubset({0, 1}):
        raise RuntimeError("Non-finite feature value or invalid binary label")
    if feature_df.shape[0] != EXPECTED_FEATURES:
        raise RuntimeError(f"Unexpected feature metadata rows: {feature_df.shape[0]}")
    if row_df.shape[0] != EXPECTED_ROWS:
        raise RuntimeError(f"Unexpected row metadata rows: {row_df.shape[0]}")
    if feature_df["feature_index"].tolist() != list(range(EXPECTED_FEATURES)):
        raise RuntimeError("feature_index is not a complete zero-based sequence")
    if row_df["row_index"].tolist() != list(range(EXPECTED_ROWS)):
        raise RuntimeError("row_index is not a complete zero-based sequence")
    if row_df["window_id"].duplicated().any():
        raise RuntimeError("window_id is not unique")
    if not np.array_equal(normalize_strings(row_df["split"].to_numpy()), split):
        raise RuntimeError("row_metadata split does not match matrix split")
    if not np.array_equal(row_df["y_binary"].to_numpy(dtype=np.int8), y):
        raise RuntimeError("row_metadata labels do not match matrix labels")

    split_counts = {name: int((split == name).sum()) for name in EXPECTED_SPLITS}
    if split_counts != EXPECTED_SPLITS:
        raise RuntimeError(f"Unexpected split counts: {split_counts}")
    observed_groups = set(feature_df["feature_group"].astype(str))
    expected_groups = {group_id for group_id, _, _ in GROUPS}
    if observed_groups != expected_groups:
        raise RuntimeError(
            f"Feature-group set mismatch; observed={sorted(observed_groups)}, "
            f"expected={sorted(expected_groups)}"
        )
    for group_id, _, expected_count in GROUPS:
        count = int((feature_df["feature_group"] == group_id).sum())
        if count != expected_count:
            raise RuntimeError(f"Unexpected count for {group_id}: {count} != {expected_count}")
    if sum(item[2] for item in GROUPS) != EXPECTED_FEATURES:
        raise RuntimeError("Locked feature-group counts do not sum to 1827")
    return x, y, split, feature_df, row_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    work_dir = args.work_dir.resolve()
    allowed_parent = MODEL_DIR.resolve()
    if output_dir.parent != allowed_parent or work_dir.parent != allowed_parent:
        raise RuntimeError("Output and work directories must be direct children of the locked RF model directory")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing final output: {output_dir}")
    if work_dir.exists():
        raise FileExistsError(f"Refusing to reuse existing work directory: {work_dir}")
    if output_dir.name != "group_leave_one_out_ablation_seed42_v1":
        raise RuntimeError(f"Unexpected final directory name: {output_dir.name}")
    work_dir.mkdir(mode=0o750)
    checkpoint_dir = work_dir / "checkpoints"
    checkpoint_dir.mkdir(mode=0o750)

    x, y, split, feature_df, row_df = validate_inputs()
    indices = {name: np.flatnonzero(split == name) for name in EXPECTED_SPLITS}
    full_model = joblib.load(FULL_MODEL)
    if int(full_model.n_features_in_) != EXPECTED_FEATURES:
        raise RuntimeError("Full model feature count mismatch")
    for key, expected in RF_PARAMS.items():
        observed = full_model.get_params().get(key)
        if observed != expected:
            raise RuntimeError(f"Full model parameter mismatch for {key}: {observed!r} != {expected!r}")

    locked_metrics = pd.read_csv(FULL_METRICS, sep="\t").set_index("split")
    all_metrics: list[dict] = []
    summary: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []

    baseline_metrics: dict[str, dict] = {}
    for split_name, idx in indices.items():
        score = positive_scores(full_model, x[idx])
        m = metrics(y[idx], score)
        baseline_metrics[split_name] = m
        for metric_name in ("auroc", "auprc"):
            if abs(float(locked_metrics.loc[split_name, metric_name]) - float(m[metric_name])) > 1e-12:
                raise RuntimeError(f"Baseline {split_name} {metric_name} does not reproduce locked RF metrics")
        all_metrics.append({
            "model_variant": "full_model",
            "removed_group_id": "none",
            "removed_group": "None (full model)",
            "split": split_name,
            **m,
        })
        if split_name == "test":
            prediction_frames.append(pd.DataFrame({
                "model_variant": "full_model",
                "removed_group_id": "none",
                "removed_group": "None (full model)",
                "row_index": idx,
                "window_id": row_df.iloc[idx]["window_id"].to_numpy(),
                "y_true": y[idx],
                "y_score": score,
            }))
    baseline_test = baseline_metrics["test"]
    summary.append({
        "rank_order": 0,
        "model_variant": "full_model",
        "removed_group_id": "none",
        "removed_group": "None (full model)",
        "removed_features": 0,
        "remaining_features": EXPECTED_FEATURES,
        "test_auroc": baseline_test["auroc"],
        "delta_auroc_vs_full": 0.0,
        "test_auprc": baseline_test["auprc"],
        "delta_auprc_vs_full": 0.0,
    })

    group_array = feature_df["feature_group"].astype(str).to_numpy()
    for rank_order, (group_id, group_label, expected_count) in enumerate(GROUPS, start=1):
        keep = group_array != group_id
        removed_count = int((~keep).sum())
        if removed_count != expected_count:
            raise RuntimeError(f"Locked removal count failed for {group_id}")
        model = RandomForestClassifier(n_jobs=args.n_jobs, **RF_PARAMS)
        model.fit(x[indices["train"]][:, keep], y[indices["train"]])
        variant = f"drop_{group_id}"
        group_metrics: dict[str, dict] = {}
        test_score = None
        for split_name, idx in indices.items():
            score = positive_scores(model, x[idx][:, keep])
            m = metrics(y[idx], score)
            group_metrics[split_name] = m
            all_metrics.append({
                "model_variant": variant,
                "removed_group_id": group_id,
                "removed_group": group_label,
                "split": split_name,
                **m,
            })
            if split_name == "test":
                test_score = score
                prediction_frames.append(pd.DataFrame({
                    "model_variant": variant,
                    "removed_group_id": group_id,
                    "removed_group": group_label,
                    "row_index": idx,
                    "window_id": row_df.iloc[idx]["window_id"].to_numpy(),
                    "y_true": y[idx],
                    "y_score": score,
                }))
        test_m = group_metrics["test"]
        summary.append({
            "rank_order": rank_order,
            "model_variant": variant,
            "removed_group_id": group_id,
            "removed_group": group_label,
            "removed_features": removed_count,
            "remaining_features": int(keep.sum()),
            "test_auroc": test_m["auroc"],
            "delta_auroc_vs_full": float(baseline_test["auroc"] - test_m["auroc"]),
            "test_auprc": test_m["auprc"],
            "delta_auprc_vs_full": float(baseline_test["auprc"] - test_m["auprc"]),
        })
        checkpoint = {
            "status": "PASS",
            "model_variant": variant,
            "removed_group_id": group_id,
            "removed_group": group_label,
            "removed_features": removed_count,
            "remaining_features": int(keep.sum()),
            "metrics": group_metrics,
        }
        write_json(checkpoint_dir / f"{rank_order:02d}_{group_id}_metrics.json", checkpoint)
        np.savez_compressed(
            checkpoint_dir / f"{rank_order:02d}_{group_id}_test_scores.npz",
            row_index=indices["test"], y_true=y[indices["test"]], y_score=test_score,
        )
        del model

    summary_df = pd.DataFrame(summary)
    metrics_df = pd.DataFrame(all_metrics)
    predictions_df = pd.concat(prediction_frames, ignore_index=True)
    if summary_df.shape[0] != 11 or metrics_df.shape[0] != 33:
        raise RuntimeError("Unexpected output row count for summary or all metrics")
    if predictions_df.shape[0] != 11 * EXPECTED_SPLITS["test"]:
        raise RuntimeError("Unexpected test prediction row count")
    numeric_cols = ["test_auroc", "delta_auroc_vs_full", "test_auprc", "delta_auprc_vs_full"]
    if not np.isfinite(summary_df[numeric_cols].to_numpy()).all():
        raise RuntimeError("Non-finite summary metric")

    summary_path = work_dir / "rf_group_leave_one_out_test_summary.tsv"
    metrics_path = work_dir / "rf_group_leave_one_out_all_metrics.tsv"
    predictions_path = work_dir / "rf_group_leave_one_out_test_predictions.tsv"
    summary_df.to_csv(summary_path, sep="\t", index=False)
    metrics_df.to_csv(metrics_path, sep="\t", index=False)
    predictions_df.to_csv(predictions_path, sep="\t", index=False)

    metadata = {
        "status": "PASS",
        "analysis": "10-group drop-one-group Random Forest ablation",
        "species": "Bacillus subtilis 168",
        "design_match": "E. coli formal strict500 seed42 leave-one-group-out ablation",
        "no_hyperparameter_retuning": True,
        "seed": SEED,
        "matrix": str(MATRIX),
        "matrix_sha256": EXPECTED_MATRIX_SHA256,
        "full_model": str(FULL_MODEL),
        "full_model_sha256": EXPECTED_MODEL_SHA256,
        "feature_names": str(FEATURE_NAMES),
        "row_metadata": str(ROW_METADATA),
        "rows": EXPECTED_ROWS,
        "features": EXPECTED_FEATURES,
        "split_counts": EXPECTED_SPLITS,
        "rf_params": {**RF_PARAMS, "n_jobs": args.n_jobs},
        "group_order": [
            {"group_id": group_id, "label": label, "feature_count": count}
            for group_id, label, count in GROUPS
        ],
        "baseline_test": baseline_test,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sklearn_version": sklearn.__version__,
        "output_sha256": {
            path.name: sha256(path)
            for path in (summary_path, metrics_path, predictions_path)
        },
    }
    write_json(work_dir / "run_metadata.json", metadata)
    (work_dir / "ABLATION_COMPLETE").write_text("PASS\n", encoding="utf-8")

    if output_dir.exists():
        raise FileExistsError(f"Final output appeared during run; refusing overwrite: {output_dir}")
    os.replace(work_dir, output_dir)
    print(f"PASS: finalized {output_dir}")
    print(summary_df.to_csv(sep="\t", index=False))


if __name__ == "__main__":
    main()
