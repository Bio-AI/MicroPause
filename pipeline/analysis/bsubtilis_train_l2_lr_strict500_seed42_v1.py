#!/usr/bin/env python3

import argparse
import csv
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np


PROJECT = Path("/data/szhao_data/03_Bacterial/species/bsubtilis")
DATASET_DIR = PROJECT / "results/model_input/shared_summit_201bp_stratified_matched_negative_v1"
FEATURE_DIR = DATASET_DIR / "features/full_feature_rf_v2_dnashape_strict500_frozen_v1"
MATRIX = FEATURE_DIR / "bsubtilis_full_feature_rf_v2_dnashape_strict500_frozen_matrix.npz"
ROW_META = FEATURE_DIR / "row_metadata.tsv"
FEATURE_NAMES = FEATURE_DIR / "feature_names.tsv"
FEATURE_MANIFEST = FEATURE_DIR / "build_manifest.json"
FROZEN_DIR = DATASET_DIR / "splits/block50kb_seed42_strict500_frozen"
FROZEN_IDS = FROZEN_DIR / "strict500_retained_window_ids.tsv"
FREEZE_MANIFEST = FROZEN_DIR / "freeze_manifest.json"
ENGINE = Path("/data/szhao_data/03_Bacterial/scripts/codex_train_full_feature_l2_lr_strict500_seed42_v1.py")

EXPECTED_MATRIX_SHA256 = "68f12d7f90859ff478dcc61c359a5d5a5840750414c9cf9355a14ec106ce92c3"
EXPECTED_ENGINE_SHA256 = "2348a19767fc5ec49be3a0e1991fc8dff756499fbf2d813c4987e454ecc89e1e"
EXPECTED_ROWS = 44150
EXPECTED_FEATURES = 1827
EXPECTED_SPLITS = {"train": 31005, "val": 6594, "test": 6551}
EXPECTED_LABELS = {0: 22102, 1: 22048}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_tsv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def load_engine(path):
    spec = importlib.util.spec_from_file_location("ecoli_l2_lr_strict500_engine", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import LR engine: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--final-outdir", required=True, type=Path)
    args = parser.parse_args()
    outdir = args.outdir.resolve()
    final_outdir = args.final_outdir.resolve()
    expected_parent = (PROJECT / "results/model_lr").resolve()
    if outdir.parent != expected_parent or ".work_" not in outdir.name:
        raise RuntimeError(f"Refusing unexpected LR work output: {outdir}")
    if final_outdir.parent != expected_parent or final_outdir.name != "full_feature_l2_strict500_seed42_v1":
        raise RuntimeError(f"Refusing unexpected LR final output: {final_outdir}")
    if outdir.exists() or final_outdir.exists():
        raise RuntimeError("Refusing to overwrite an existing LR output")

    matrix_sha = sha256_file(MATRIX)
    engine_sha = sha256_file(ENGINE)
    if matrix_sha != EXPECTED_MATRIX_SHA256:
        raise RuntimeError(f"Feature matrix SHA256 changed: {matrix_sha}")
    if engine_sha != EXPECTED_ENGINE_SHA256:
        raise RuntimeError(f"Formal E. coli LR engine SHA256 changed: {engine_sha}")

    engine = load_engine(ENGINE)

    def validate_inputs_bsubtilis():
        matrix = np.load(MATRIX, allow_pickle=True)
        x = matrix["X"]
        y = matrix["y"].astype(np.int8)
        split = matrix["split"].astype(str)
        matrix_feature_names = matrix["feature_names"].astype(str)
        row_metadata = read_tsv(ROW_META)
        feature_rows = read_tsv(FEATURE_NAMES)
        feature_rows.sort(key=lambda row: int(row["feature_index"]))
        feature_names = np.asarray([row["feature_name"] for row in feature_rows], dtype=str)
        feature_groups = np.asarray([row["feature_group"] for row in feature_rows], dtype=str)
        if x.shape != (EXPECTED_ROWS, EXPECTED_FEATURES):
            raise RuntimeError(f"Unexpected LR matrix shape: {x.shape}")
        if len(row_metadata) != EXPECTED_ROWS or len(feature_rows) != EXPECTED_FEATURES:
            raise RuntimeError("LR metadata does not align with matrix")
        if not np.array_equal(matrix_feature_names, feature_names):
            raise RuntimeError("LR feature names differ between NPZ and TSV")
        if not np.isfinite(x).all():
            raise RuntimeError("LR feature matrix contains non-finite values")
        if dict(Counter(split.tolist())) != EXPECTED_SPLITS:
            raise RuntimeError(f"Unexpected LR split counts: {dict(Counter(split.tolist()))}")
        if dict(Counter(int(value) for value in y.tolist())) != EXPECTED_LABELS:
            raise RuntimeError("Unexpected LR label counts")
        if len({row["window_id"] for row in row_metadata}) != EXPECTED_ROWS:
            raise RuntimeError("Duplicate window_id in LR row metadata")
        with FREEZE_MANIFEST.open() as handle:
            freeze_manifest = json.load(handle)
        if freeze_manifest.get("status") != "PASS" or freeze_manifest.get("strict_rows") != EXPECTED_ROWS:
            raise RuntimeError("LR frozen split manifest is not PASS")
        with FEATURE_MANIFEST.open() as handle:
            feature_manifest = json.load(handle)
        if feature_manifest.get("status") != "PASS" or feature_manifest.get("n_features") != EXPECTED_FEATURES:
            raise RuntimeError("LR feature manifest is not PASS")
        indices = np.arange(EXPECTED_ROWS, dtype=np.int64)
        print("LR_BSUB_STRICT_FROZEN_INPUT_VALIDATED", flush=True)
        return x, y, split, row_metadata, feature_names, feature_groups, indices, freeze_manifest

    engine.DATASET_DIR = DATASET_DIR
    engine.FEATURE_DIR = FEATURE_DIR
    engine.MATRIX_NPZ = MATRIX
    engine.ROW_METADATA_TSV = ROW_META
    engine.FEATURE_NAMES_TSV = FEATURE_NAMES
    engine.FROZEN_DIR = FROZEN_DIR
    engine.FROZEN_IDS_TSV = FROZEN_IDS
    engine.FREEZE_MANIFEST_JSON = FREEZE_MANIFEST
    engine.OUTDIR = outdir
    engine.SCALER_PATH = outdir / "standard_scaler.joblib"
    engine.MODEL_PATH = outdir / "logistic_regression_model.joblib"
    engine.GRID_PATH = outdir / "c_grid_validation.tsv"
    engine.METRICS_PATH = outdir / "metrics.tsv"
    engine.PREDICTIONS_PATH = outdir / "predictions_all_splits.tsv"
    engine.COEFFICIENTS_PATH = outdir / "standardized_coefficients.tsv"
    engine.GROUP_COEFFICIENTS_PATH = outdir / "coefficient_group_summary.tsv"
    engine.METADATA_PATH = outdir / "run_metadata.json"
    engine.COMPLETE_FLAG = outdir / "TRAINING_COMPLETE"
    engine.EXPECTED_ROWS = EXPECTED_ROWS
    engine.EXPECTED_FEATURES = EXPECTED_FEATURES
    engine.EXPECTED_FROZEN_ROWS = EXPECTED_ROWS
    engine.EXPECTED_SPLIT_COUNTS = EXPECTED_SPLITS
    engine.validate_inputs = validate_inputs_bsubtilis
    engine.main()

    metrics = read_tsv(outdir / "metrics.tsv")
    if [row["split"] for row in metrics] != ["train", "val", "test"]:
        raise RuntimeError("LR metrics splits are missing or out of order")
    for row in metrics:
        split_name = row["split"]
        if int(row["n"]) != EXPECTED_SPLITS[split_name]:
            raise RuntimeError(f"Unexpected LR {split_name} row count")
        for metric in ("auroc", "auprc", "accuracy_0.5", "f1_0.5"):
            value = float(row[metric])
            if not 0.0 <= value <= 1.0:
                raise RuntimeError(f"Invalid LR {metric}: {value}")

    grid = read_tsv(outdir / "c_grid_validation.tsv")
    if len(grid) != 5 or [float(row["C"]) for row in grid] != [0.001, 0.01, 0.1, 1.0, 10.0]:
        raise RuntimeError("LR C grid differs from the formal workflow")
    metadata_path = outdir / "run_metadata.json"
    with metadata_path.open() as handle:
        metadata = json.load(handle)
    metadata.update({
        "species": "Bacillus subtilis 168",
        "source_dataset_already_strict500_frozen": True,
        "locked_ecoli_lr_engine": str(ENGINE),
        "locked_ecoli_lr_engine_sha256": engine_sha,
        "matrix_sha256": matrix_sha,
        "scaler": str(final_outdir / "standard_scaler.joblib"),
        "model_file": str(final_outdir / "logistic_regression_model.joblib"),
        "grid_file": str(final_outdir / "c_grid_validation.tsv"),
        "metrics_file": str(final_outdir / "metrics.tsv"),
        "predictions_file": str(final_outdir / "predictions_all_splits.tsv"),
        "coefficients_file": str(final_outdir / "standardized_coefficients.tsv"),
    })
    with metadata_path.open("w") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")

    required_outputs = [
        outdir / "standard_scaler.joblib",
        outdir / "logistic_regression_model.joblib",
        outdir / "c_grid_validation.tsv",
        outdir / "metrics.tsv",
        outdir / "predictions_all_splits.tsv",
        outdir / "standardized_coefficients.tsv",
        outdir / "coefficient_group_summary.tsv",
        metadata_path,
        outdir / "TRAINING_COMPLETE",
    ]
    manifest = {
        "status": "PASS",
        "model": "L2 LogisticRegression",
        "species": "Bacillus subtilis 168",
        "seed": 42,
        "n_rows": EXPECTED_ROWS,
        "n_features": EXPECTED_FEATURES,
        "split_counts": EXPECTED_SPLITS,
        "C_grid": [0.001, 0.01, 0.1, 1.0, 10.0],
        "selection_split": "val",
        "test_used_for_scaling_or_selection": False,
        "matrix": str(MATRIX),
        "matrix_sha256": matrix_sha,
        "training_engine": str(ENGINE),
        "training_engine_sha256": engine_sha,
        "output_files": {
            str(final_outdir / path.name): sha256_file(path) for path in required_outputs
        },
    }
    with (outdir / "training_manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print("BSUB_LR_FINAL_QC_PASS", flush=True)


if __name__ == "__main__":
    main()
