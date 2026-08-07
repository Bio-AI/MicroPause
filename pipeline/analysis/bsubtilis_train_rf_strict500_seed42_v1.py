#!/usr/bin/env python3

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path


PROJECT = Path("/data/szhao_data/03_Bacterial/species/bsubtilis")
FEATURE_DIR = (
    PROJECT
    / "results/model_input/shared_summit_201bp_stratified_matched_negative_v1"
    / "features/full_feature_rf_v2_dnashape_strict500_frozen_v1"
)
MATRIX = FEATURE_DIR / "bsubtilis_full_feature_rf_v2_dnashape_strict500_frozen_matrix.npz"
FEATURES_TSV = FEATURE_DIR / "feature_names.tsv"
ROW_META_TSV = FEATURE_DIR / "row_metadata.tsv"
FEATURE_MANIFEST = FEATURE_DIR / "build_manifest.json"
ENGINE = Path("/data/szhao_data/03_Bacterial/scripts/codex_train_full_feature_rf_v2_dnashape_strict500.py")

EXPECTED_MATRIX_SHA256 = "68f12d7f90859ff478dcc61c359a5d5a5840750414c9cf9355a14ec106ce92c3"
EXPECTED_ENGINE_SHA256 = "c2ca778707e0175db19de31c66069217eee1e14fb803eadb81e2fca3bdfa2829"
EXPECTED_SPLITS = {"train": 31005, "val": 6594, "test": 6551}
EXPECTED_ROWS = 44150
EXPECTED_FEATURES = 1827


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
    spec = importlib.util.spec_from_file_location("ecoli_rf_strict500_engine", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import RF engine: {path}")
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
    expected_parent = (PROJECT / "results/model_rf").resolve()
    if outdir.parent != expected_parent or ".work_" not in outdir.name:
        raise RuntimeError(f"Refusing unexpected RF work output: {outdir}")
    if final_outdir.parent != expected_parent or final_outdir.name != "full_feature_rf_v2_dnashape_strict500_seed42_v1":
        raise RuntimeError(f"Refusing unexpected RF final output: {final_outdir}")
    if outdir.exists() or final_outdir.exists():
        raise RuntimeError("Refusing to overwrite an existing RF output")

    matrix_sha = sha256_file(MATRIX)
    engine_sha = sha256_file(ENGINE)
    if matrix_sha != EXPECTED_MATRIX_SHA256:
        raise RuntimeError(f"Feature matrix SHA256 changed: {matrix_sha}")
    if engine_sha != EXPECTED_ENGINE_SHA256:
        raise RuntimeError(f"Formal E. coli RF engine SHA256 changed: {engine_sha}")
    with FEATURE_MANIFEST.open() as handle:
        feature_manifest = json.load(handle)
    if feature_manifest.get("status") != "PASS" or feature_manifest.get("n_rows") != EXPECTED_ROWS:
        raise RuntimeError("Feature build manifest is not the approved PASS dataset")

    engine = load_engine(ENGINE)
    engine.FEATURE_DIR = FEATURE_DIR
    engine.MATRIX = MATRIX
    engine.FEATURES_TSV = FEATURES_TSV
    engine.ROW_META_TSV = ROW_META_TSV
    engine.OUTDIR = outdir
    engine.main()

    metrics = read_tsv(outdir / "metrics.tsv")
    if [row["split"] for row in metrics] != ["train", "val", "test"]:
        raise RuntimeError("RF metrics splits are missing or out of order")
    for row in metrics:
        split_name = row["split"]
        if int(row["n"]) != EXPECTED_SPLITS[split_name]:
            raise RuntimeError(f"Unexpected RF {split_name} row count")
        for metric in ("auroc", "auprc"):
            value = float(row[metric])
            if not 0.0 <= value <= 1.0:
                raise RuntimeError(f"Invalid RF {metric}: {value}")

    strict_qc = read_tsv(outdir / "strict500_filter_qc.tsv")
    if sum(int(row["removed_n"]) for row in strict_qc) != 0:
        raise RuntimeError("RF unexpectedly removed rows from the already frozen strict500 matrix")
    metadata_path = outdir / "run_metadata.json"
    with metadata_path.open() as handle:
        metadata = json.load(handle)
    if metadata.get("rows_original") != EXPECTED_ROWS or metadata.get("rows_kept") != EXPECTED_ROWS:
        raise RuntimeError("RF engine did not retain all frozen rows")
    if metadata.get("cross_split_pairs_le_threshold_after_filter") != 0:
        raise RuntimeError("RF input contains a cross-split pair within 500 bp")
    if metadata.get("cross_split_min_center_distance_after_filter", 0) <= 500:
        raise RuntimeError("RF input does not satisfy strict500")
    metadata.update({
        "species": "Bacillus subtilis 168",
        "source_dataset_already_strict500_frozen": True,
        "locked_ecoli_rf_engine": str(ENGINE),
        "locked_ecoli_rf_engine_sha256": engine_sha,
        "matrix_sha256": matrix_sha,
        "output_dir": str(final_outdir),
    })
    with metadata_path.open("w") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")

    required_outputs = [
        outdir / "metrics.tsv",
        outdir / "predictions_all_splits.tsv",
        outdir / "feature_importance_gini.tsv",
        outdir / "feature_group_importance_gini.tsv",
        outdir / "random_forest_model.joblib",
        metadata_path,
        outdir / "strict500_filter_qc.tsv",
    ]
    manifest = {
        "status": "PASS",
        "model": "RandomForestClassifier",
        "species": "Bacillus subtilis 168",
        "seed": 42,
        "n_estimators": 500,
        "n_rows": EXPECTED_ROWS,
        "n_features": EXPECTED_FEATURES,
        "split_counts": EXPECTED_SPLITS,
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
    print("BSUB_RF_FINAL_QC_PASS", flush=True)


if __name__ == "__main__":
    main()
