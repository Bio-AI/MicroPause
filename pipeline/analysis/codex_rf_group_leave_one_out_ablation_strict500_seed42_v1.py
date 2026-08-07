#!/usr/bin/env python3

import csv
import gc
import json
import os
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score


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

FULL_MODEL_DIR = (
    BASE / "results/model_rf/full_feature_rf_v2_dnashape_seed42_strict500"
)
FULL_MODEL_PATH = FULL_MODEL_DIR / "random_forest_model.joblib"
FULL_PREDICTIONS_TSV = FULL_MODEL_DIR / "predictions_all_splits.tsv"
OUTDIR = FULL_MODEL_DIR / "group_leave_one_out_ablation_seed42_v1"
CHECKPOINT_DIR = OUTDIR / "checkpoints"

SUMMARY_PATH = OUTDIR / "rf_group_leave_one_out_test_summary.tsv"
ALL_METRICS_PATH = OUTDIR / "rf_group_leave_one_out_all_metrics.tsv"
TEST_PREDICTIONS_PATH = OUTDIR / "rf_group_leave_one_out_test_predictions.tsv"
METADATA_PATH = OUTDIR / "run_metadata.json"
COMPLETE_FLAG = OUTDIR / "ABLATION_COMPLETE"

SEED = 42
EXPECTED_ROWS = 70240
EXPECTED_FEATURES = 1827
EXPECTED_FROZEN_ROWS = 69726
EXPECTED_SPLIT_COUNTS = {"train": 49065, "val": 10196, "test": 10465}
EXPECTED_FULL_TEST_AUROC = 0.8684576244874851
EXPECTED_FULL_TEST_AUPRC = 0.8755528442361522

GROUPS = [
    ("DNA_shape_DNAshapeR", "DNA shape"),
    ("positional_nucleotide", "Positional nucleotide"),
    ("stacking_energy", "Stacking energy"),
    ("RNA_DNA_hybrid_approx", "RNA-DNA hybrid"),
    ("RNA_hairpin_MFE", "RNA hairpin/MFE"),
    ("G4_features_python", "G4 features"),
    ("kmer5", "5-mer"),
    ("kmer3", "3-mer"),
    ("kmer4", "4-mer"),
    ("GC_composition", "GC/composition"),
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


def read_tsv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def atomic_write_tsv(path, rows, fieldnames):
    temp = path.with_suffix(path.suffix + ".tmp")
    with open(temp, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            delimiter="\t",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def atomic_write_json(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    with open(temp, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temp, path)


def metric_row(removed_group, removed_group_id, split_name, y_true, score):
    return {
        "removed_group": removed_group,
        "removed_group_id": removed_group_id,
        "split": split_name,
        "n": int(len(y_true)),
        "positive": int(np.sum(y_true == 1)),
        "negative": int(np.sum(y_true == 0)),
        "auroc": float(roc_auc_score(y_true, score)),
        "auprc": float(average_precision_score(y_true, score)),
    }


def validate_and_load_inputs():
    required = (
        MATRIX_NPZ,
        ROW_METADATA_TSV,
        FEATURE_NAMES_TSV,
        FROZEN_IDS_TSV,
        FULL_MODEL_PATH,
        FULL_PREDICTIONS_TSV,
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    with np.load(MATRIX_NPZ, allow_pickle=True) as matrix:
        x = matrix["X"]
        y = matrix["y"].astype(np.int8)
        split = matrix["split"].astype(str)
        matrix_feature_names = matrix["feature_names"].astype(str)

    row_metadata = read_tsv(ROW_METADATA_TSV)
    feature_rows = read_tsv(FEATURE_NAMES_TSV)
    frozen_rows = read_tsv(FROZEN_IDS_TSV)

    if x.shape != (EXPECTED_ROWS, EXPECTED_FEATURES):
        raise RuntimeError(f"Unexpected feature matrix shape: {x.shape}")
    if len(row_metadata) != EXPECTED_ROWS:
        raise RuntimeError("Row metadata does not align with the matrix")
    if len(feature_rows) != EXPECTED_FEATURES:
        raise RuntimeError("Feature metadata does not align with the matrix")
    if len(frozen_rows) != EXPECTED_FROZEN_ROWS:
        raise RuntimeError("Frozen strict500 row count changed")
    if not np.isfinite(x).all():
        raise RuntimeError("Feature matrix contains NaN or infinite values")

    feature_rows.sort(key=lambda row: int(row["feature_index"]))
    expected_indices = list(range(EXPECTED_FEATURES))
    observed_indices = [int(row["feature_index"]) for row in feature_rows]
    if observed_indices != expected_indices:
        raise RuntimeError("Feature indices are not exactly 0..1826")
    feature_names = np.asarray(
        [row["feature_name"] for row in feature_rows], dtype=str
    )
    feature_groups = np.asarray(
        [row["feature_group"] for row in feature_rows], dtype=str
    )
    if not np.array_equal(feature_names, matrix_feature_names):
        raise RuntimeError("Feature names differ between NPZ and feature_names.tsv")

    frozen_indices = np.asarray(
        [int(row["original_row_index"]) for row in frozen_rows], dtype=np.int64
    )
    if len(np.unique(frozen_indices)) != EXPECTED_FROZEN_ROWS:
        raise RuntimeError("Frozen strict500 row indices are not unique")
    if frozen_indices.min() < 0 or frozen_indices.max() >= EXPECTED_ROWS:
        raise RuntimeError("A frozen strict500 row index is outside the matrix")

    frozen_ids = np.asarray([row["window_id"] for row in frozen_rows], dtype=str)
    metadata_ids = np.asarray([row["window_id"] for row in row_metadata], dtype=str)
    if not np.array_equal(metadata_ids[frozen_indices], frozen_ids):
        raise RuntimeError("Frozen window IDs do not align with original row indices")

    full_prediction_rows = read_tsv(FULL_PREDICTIONS_TSV)
    full_prediction_indices = np.asarray(
        [int(row["row_index"]) for row in full_prediction_rows], dtype=np.int64
    )
    if not np.array_equal(np.sort(full_prediction_indices), np.sort(frozen_indices)):
        raise RuntimeError(
            "Frozen strict500 row IDs differ from rows used by the full RF model"
        )

    split_indices = {}
    frozen_mask = np.zeros(EXPECTED_ROWS, dtype=bool)
    frozen_mask[frozen_indices] = True
    for split_name, expected_n in EXPECTED_SPLIT_COUNTS.items():
        indices = np.where(frozen_mask & (split == split_name))[0]
        if len(indices) != expected_n:
            raise RuntimeError(
                f"Unexpected {split_name} count: {len(indices)} != {expected_n}"
            )
        split_indices[split_name] = indices

    observed_groups = set(feature_groups)
    expected_groups = {group_id for group_id, _ in GROUPS}
    if observed_groups != expected_groups:
        raise RuntimeError(
            "Feature groups changed: "
            f"observed={sorted(observed_groups)} expected={sorted(expected_groups)}"
        )
    return x, y, feature_names, feature_groups, row_metadata, split_indices


def validate_full_model(x, y, split_indices):
    model = joblib.load(FULL_MODEL_PATH)
    expected_params = {
        **RF_PARAMS,
        "n_jobs": -1,
    }
    for name, expected in expected_params.items():
        observed = model.get_params()[name]
        if observed != expected:
            raise RuntimeError(
                f"Full RF parameter changed: {name}={observed!r}, expected {expected!r}"
            )
    if len(model.estimators_) != 500 or model.n_features_in_ != EXPECTED_FEATURES:
        raise RuntimeError("Full RF does not contain 500 trees and 1,827 features")

    metrics = []
    scores = {}
    for split_name in ("train", "val", "test"):
        indices = split_indices[split_name]
        score = model.predict_proba(x[indices])[:, 1]
        scores[split_name] = score
        metrics.append(
            metric_row("None", "none", split_name, y[indices], score)
        )

    test_metric = next(row for row in metrics if row["split"] == "test")
    if not np.isclose(test_metric["auroc"], EXPECTED_FULL_TEST_AUROC, atol=1e-12):
        raise RuntimeError("Full-model Test AUROC no longer matches the frozen result")
    if not np.isclose(test_metric["auprc"], EXPECTED_FULL_TEST_AUPRC, atol=1e-12):
        raise RuntimeError("Full-model Test AUPRC no longer matches the frozen result")
    del model
    gc.collect()
    return metrics, scores


def checkpoint_paths(group_id):
    return (
        CHECKPOINT_DIR / f"{group_id}.metrics.json",
        CHECKPOINT_DIR / f"{group_id}.test_scores.npz",
    )


def load_complete_checkpoint(group_id, expected_test_indices, expected_y):
    metrics_path, scores_path = checkpoint_paths(group_id)
    if not metrics_path.is_file() or not scores_path.is_file():
        return None
    with open(metrics_path) as handle:
        payload = json.load(handle)
    with np.load(scores_path) as saved:
        row_indices = saved["row_indices"].astype(np.int64)
        y_true = saved["y_true"].astype(np.int8)
        score = saved["score"].astype(float)
    if not np.array_equal(row_indices, expected_test_indices):
        raise RuntimeError(f"Checkpoint test indices changed for {group_id}")
    if not np.array_equal(y_true, expected_y):
        raise RuntimeError(f"Checkpoint labels changed for {group_id}")
    if len(score) != len(expected_y) or not np.isfinite(score).all():
        raise RuntimeError(f"Invalid checkpoint scores for {group_id}")
    payload["test_score"] = score
    return payload


def save_checkpoint(group_id, payload, test_indices, y_test, test_score):
    metrics_path, scores_path = checkpoint_paths(group_id)
    score_temp = scores_path.with_suffix(scores_path.suffix + ".tmp.npz")
    np.savez_compressed(
        score_temp,
        row_indices=test_indices,
        y_true=y_test,
        score=test_score,
    )
    os.replace(score_temp, scores_path)
    atomic_write_json(metrics_path, payload)


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    if COMPLETE_FLAG.exists():
        print(f"ABLATION_ALREADY_COMPLETE\t{OUTDIR}", flush=True)
        return

    print("RF_GROUP_LEAVE_ONE_OUT_START", flush=True)
    print(f"matrix\t{MATRIX_NPZ}", flush=True)
    print(f"frozen_ids\t{FROZEN_IDS_TSV}", flush=True)
    print(f"full_model\t{FULL_MODEL_PATH}", flush=True)
    print(f"output_dir\t{OUTDIR}", flush=True)
    print(f"seed\t{SEED}", flush=True)

    x, y, feature_names, feature_groups, row_metadata, split_indices = (
        validate_and_load_inputs()
    )
    full_metrics, full_scores = validate_full_model(x, y, split_indices)
    full_test = next(row for row in full_metrics if row["split"] == "test")
    print(
        "FULL_BASELINE\tfeatures=1827\t"
        f"test_AUROC={full_test['auroc']:.8f}\t"
        f"test_AUPRC={full_test['auprc']:.8f}",
        flush=True,
    )

    cpus = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    all_metrics = list(full_metrics)
    test_predictions = []
    test_indices = split_indices["test"]
    y_test = y[test_indices]
    for local_i, row_i in enumerate(test_indices):
        test_predictions.append(
            {
                "removed_group": "None",
                "removed_group_id": "none",
                "row_index": int(row_i),
                "window_id": row_metadata[int(row_i)]["window_id"],
                "y_true": int(y_test[local_i]),
                "score": float(full_scores["test"][local_i]),
            }
        )
    del full_scores

    model_payloads = []
    for group_number, (group_id, display_name) in enumerate(GROUPS, start=1):
        remove_mask = feature_groups == group_id
        removed_features = int(remove_mask.sum())
        keep_columns = np.where(~remove_mask)[0]
        remaining_features = int(len(keep_columns))
        checkpoint = load_complete_checkpoint(group_id, test_indices, y_test)
        if checkpoint is None:
            print(
                f"ABLATION_TRAIN_START\t{group_number}/{len(GROUPS)}\t"
                f"removed={display_name}\tremoved_features={removed_features}\t"
                f"remaining_features={remaining_features}",
                flush=True,
            )
            model = RandomForestClassifier(n_jobs=cpus, **RF_PARAMS)
            train_indices = split_indices["train"]
            model.fit(x[train_indices][:, keep_columns], y[train_indices])

            metrics = []
            scores = {}
            for split_name in ("train", "val", "test"):
                indices = split_indices[split_name]
                score = model.predict_proba(x[indices][:, keep_columns])[:, 1]
                scores[split_name] = score
                metrics.append(
                    metric_row(
                        display_name,
                        group_id,
                        split_name,
                        y[indices],
                        score,
                    )
                )
            test_metric = next(row for row in metrics if row["split"] == "test")
            checkpoint = {
                "status": "complete",
                "removed_group": display_name,
                "removed_group_id": group_id,
                "removed_features": removed_features,
                "remaining_features": remaining_features,
                "seed": SEED,
                "rf_params": {**RF_PARAMS, "n_jobs": cpus},
                "metrics": metrics,
            }
            save_checkpoint(
                group_id,
                checkpoint,
                test_indices,
                y_test,
                scores["test"],
            )
            checkpoint["test_score"] = scores["test"]
            print(
                f"ABLATION_TRAIN_DONE\tremoved={display_name}\t"
                f"test_AUROC={test_metric['auroc']:.8f}\t"
                f"test_AUPRC={test_metric['auprc']:.8f}",
                flush=True,
            )
            del model, scores
            gc.collect()
        else:
            print(
                f"ABLATION_CHECKPOINT_REUSED\tremoved={display_name}",
                flush=True,
            )

        model_payloads.append(checkpoint)
        all_metrics.extend(checkpoint["metrics"])
        for local_i, row_i in enumerate(test_indices):
            test_predictions.append(
                {
                    "removed_group": display_name,
                    "removed_group_id": group_id,
                    "row_index": int(row_i),
                    "window_id": row_metadata[int(row_i)]["window_id"],
                    "y_true": int(y_test[local_i]),
                    "score": float(checkpoint["test_score"][local_i]),
                }
            )

    summary_rows = [
        {
            "removed_group": "None",
            "remaining_features": EXPECTED_FEATURES,
            "test_auroc": full_test["auroc"],
            "auroc_loss": 0.0,
            "test_auprc": full_test["auprc"],
            "auprc_loss": 0.0,
        }
    ]
    for payload in model_payloads:
        test_metric = next(
            row for row in payload["metrics"] if row["split"] == "test"
        )
        summary_rows.append(
            {
                "removed_group": payload["removed_group"],
                "remaining_features": payload["remaining_features"],
                "test_auroc": test_metric["auroc"],
                "auroc_loss": full_test["auroc"] - test_metric["auroc"],
                "test_auprc": test_metric["auprc"],
                "auprc_loss": full_test["auprc"] - test_metric["auprc"],
            }
        )

    atomic_write_tsv(
        SUMMARY_PATH,
        summary_rows,
        [
            "removed_group",
            "remaining_features",
            "test_auroc",
            "auroc_loss",
            "test_auprc",
            "auprc_loss",
        ],
    )
    atomic_write_tsv(
        ALL_METRICS_PATH,
        all_metrics,
        [
            "removed_group",
            "removed_group_id",
            "split",
            "n",
            "positive",
            "negative",
            "auroc",
            "auprc",
        ],
    )
    atomic_write_tsv(
        TEST_PREDICTIONS_PATH,
        test_predictions,
        [
            "removed_group",
            "removed_group_id",
            "row_index",
            "window_id",
            "y_true",
            "score",
        ],
    )
    atomic_write_json(
        METADATA_PATH,
        {
            "status": "complete",
            "analysis": "leave-one-feature-group-out Random Forest retraining",
            "seed": SEED,
            "rf_params": {**RF_PARAMS, "n_jobs": cpus},
            "matrix": str(MATRIX_NPZ),
            "feature_names": str(FEATURE_NAMES_TSV),
            "frozen_ids": str(FROZEN_IDS_TSV),
            "full_model": str(FULL_MODEL_PATH),
            "output_dir": str(OUTDIR),
            "rows_original": EXPECTED_ROWS,
            "rows_strict500": EXPECTED_FROZEN_ROWS,
            "split_counts": EXPECTED_SPLIT_COUNTS,
            "feature_groups": [
                {
                    "feature_group_id": group_id,
                    "display_name": display_name,
                    "n_features": int(np.sum(feature_groups == group_id)),
                }
                for group_id, display_name in GROUPS
            ],
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "python": sys.version,
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "sklearn_version": __import__("sklearn").__version__,
        },
    )
    COMPLETE_FLAG.write_text("complete\n", encoding="utf-8")

    print("RF_GROUP_LEAVE_ONE_OUT_DONE", flush=True)
    print(f"summary\t{SUMMARY_PATH}", flush=True)
    for row in summary_rows:
        print(
            f"SUMMARY\tremoved={row['removed_group']}\t"
            f"remaining={row['remaining_features']}\t"
            f"test_AUROC={row['test_auroc']:.8f}\t"
            f"AUROC_loss={row['auroc_loss']:.8f}\t"
            f"test_AUPRC={row['test_auprc']:.8f}\t"
            f"AUPRC_loss={row['auprc_loss']:.8f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
