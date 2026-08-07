#!/usr/bin/env python3

import argparse
import csv
import hashlib
import importlib.util
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np


PROJECT = Path("/data/szhao_data/03_Bacterial/species/bsubtilis")
DATA_DIR = PROJECT / "results/model_input/shared_summit_201bp_stratified_matched_negative_v1"
INPUT = (
    DATA_DIR
    / "splits/block50kb_seed42_strict500_frozen"
    / "bsubtilis_posneg201.strict500_frozen.tsv"
)
FREEZE_MANIFEST = INPUT.parent / "freeze_manifest.json"
ENGINE = Path("/data/szhao_data/03_Bacterial/scripts/codex_make_ecoli_full_feature_matrix_rf_v2.py")

EXPECTED_INPUT_SHA256 = "594ef6073c7a74ac9219c420a1064ceace300da9c2ad9df41c49fd3ab87ad0fc"
EXPECTED_ENGINE_SHA256 = "a57254cbd319b03194886d451f4b82c12394469da0f86587b2998aa7465ab119"
EXPECTED_ROWS = 44150
EXPECTED_FEATURES = 1827
EXPECTED_SPLIT_COUNTS = {"train": 31005, "val": 6594, "test": 6551}
EXPECTED_LABEL_COUNTS = {0: 22102, 1: 22048}
EXPECTED_GROUP_COUNTS = {
    "DNA_shape_DNAshapeR": 225,
    "G4_features_python": 32,
    "GC_composition": 15,
    "RNA_DNA_hybrid_approx": 24,
    "RNA_hairpin_MFE": 6,
    "kmer3": 64,
    "kmer4": 256,
    "kmer5": 1024,
    "positional_nucleotide": 160,
    "stacking_energy": 21,
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_engine(path):
    spec = importlib.util.spec_from_file_location("ecoli_full_feature_rf_v2_engine", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import feature engine: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_metric_tsv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_metric_tsv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["metric", "value"], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--final-outdir", required=True, type=Path)
    args = parser.parse_args()

    outdir = args.outdir.resolve()
    final_outdir = args.final_outdir.resolve()
    expected_features_parent = (DATA_DIR / "features").resolve()
    if outdir.parent != expected_features_parent or not outdir.name.endswith(".work_" + outdir.name.rsplit(".work_", 1)[-1]):
        raise RuntimeError(f"Refusing unexpected work output path: {outdir}")
    if ".work_" not in outdir.name:
        raise RuntimeError(f"Work output name lacks job suffix: {outdir}")
    if final_outdir.parent != expected_features_parent:
        raise RuntimeError(f"Refusing unexpected final output path: {final_outdir}")
    if final_outdir.name != "full_feature_rf_v2_dnashape_strict500_frozen_v1":
        raise RuntimeError(f"Unexpected final output name: {final_outdir.name}")
    if outdir.exists() or final_outdir.exists():
        raise RuntimeError("Refusing to overwrite existing work or final feature output")

    input_sha = sha256_file(INPUT)
    engine_sha = sha256_file(ENGINE)
    if input_sha != EXPECTED_INPUT_SHA256:
        raise RuntimeError(f"Frozen input SHA256 changed: {input_sha}")
    if engine_sha != EXPECTED_ENGINE_SHA256:
        raise RuntimeError(f"Formal E. coli feature engine SHA256 changed: {engine_sha}")

    with FREEZE_MANIFEST.open() as handle:
        freeze_manifest = json.load(handle)
    frozen_hashes = freeze_manifest.get("frozen_files", {})
    if frozen_hashes.get(str(INPUT)) != input_sha:
        raise RuntimeError("Frozen input hash does not match freeze_manifest.json")
    if freeze_manifest.get("status") != "PASS" or freeze_manifest.get("strict_rows") != EXPECTED_ROWS:
        raise RuntimeError("Frozen split manifest is not the approved 44,150-row PASS dataset")

    engine = load_engine(ENGINE)
    if len(engine.FEATURE_NAMES) != EXPECTED_FEATURES:
        raise RuntimeError(f"Feature engine schema changed: {len(engine.FEATURE_NAMES)} features")
    engine_group_counts = Counter(engine.FEATURE_GROUPS)
    if dict(engine_group_counts) != EXPECTED_GROUP_COUNTS:
        raise RuntimeError(f"Feature group schema changed: {dict(engine_group_counts)}")

    engine.INPUT = INPUT
    engine.OUTDIR = outdir
    engine.main()

    source_matrix = outdir / "ecoli_full_feature_rf_v2_dnashape_matrix.npz"
    matrix_path = outdir / "bsubtilis_full_feature_rf_v2_dnashape_strict500_frozen_matrix.npz"
    if not source_matrix.is_file():
        raise RuntimeError("Feature engine did not create the expected matrix")
    source_matrix.replace(matrix_path)

    matrix = np.load(matrix_path, allow_pickle=True)
    x = matrix["X"]
    y = matrix["y"].astype(np.int8)
    splits = matrix["split"].astype(str)
    feature_names = matrix["feature_names"].astype(str)
    if x.shape != (EXPECTED_ROWS, EXPECTED_FEATURES):
        raise RuntimeError(f"Unexpected matrix shape: {x.shape}")
    if len(feature_names) != EXPECTED_FEATURES or list(feature_names) != list(engine.FEATURE_NAMES):
        raise RuntimeError("Matrix feature names do not match the locked formal schema")
    if not np.isfinite(x).all():
        raise RuntimeError("Feature matrix contains NaN or Inf")
    split_counts = Counter(splits.tolist())
    label_counts = Counter(int(value) for value in y.tolist())
    if dict(split_counts) != EXPECTED_SPLIT_COUNTS:
        raise RuntimeError(f"Unexpected matrix split counts: {dict(split_counts)}")
    if dict(label_counts) != EXPECTED_LABEL_COUNTS:
        raise RuntimeError(f"Unexpected matrix label counts: {dict(label_counts)}")

    row_meta = read_metric_tsv(outdir / "row_metadata.tsv")
    if len(row_meta) != EXPECTED_ROWS:
        raise RuntimeError(f"Unexpected row_metadata count: {len(row_meta)}")
    if [row["window_id"] for row in row_meta] != list(dict.fromkeys(row["window_id"] for row in row_meta)):
        raise RuntimeError("Duplicate window_id in row_metadata.tsv")

    qc_path = outdir / "feature_matrix_qc_summary.tsv"
    qc_rows = read_metric_tsv(qc_path)
    replacements = {
        "input": str(INPUT),
        "output_dir": str(final_outdir),
        "tool_tmp_dir": "removed_after_successful_feature_generation",
    }
    for row in qc_rows:
        if row["metric"] in replacements:
            row["value"] = replacements[row["metric"]]
    qc_rows.extend([
        {"metric": "status", "value": "PASS"},
        {"metric": "species", "value": "Bacillus subtilis 168"},
        {"metric": "source_dataset", "value": "strict500_frozen"},
        {"metric": "source_strict500_sha256", "value": input_sha},
        {"metric": "locked_ecoli_feature_engine_sha256", "value": engine_sha},
    ])
    write_metric_tsv(qc_path, qc_rows)

    tool_tmp = outdir / "tool_tmp"
    if tool_tmp.exists():
        if tool_tmp.is_symlink() or tool_tmp.resolve().parent != outdir:
            raise RuntimeError(f"Refusing unexpected tool_tmp cleanup target: {tool_tmp}")
        shutil.rmtree(tool_tmp)

    output_files = sorted(path for path in outdir.iterdir() if path.is_file())
    manifest = {
        "status": "PASS",
        "dataset_name": "bsubtilis_full_feature_rf_v2_dnashape_strict500_frozen_v1",
        "species": "Bacillus subtilis 168",
        "source_dataset": str(INPUT),
        "source_dataset_sha256": input_sha,
        "feature_engine": str(ENGINE),
        "feature_engine_sha256": engine_sha,
        "n_rows": int(x.shape[0]),
        "n_features": int(x.shape[1]),
        "split_counts": dict(split_counts),
        "label_counts": {str(key): value for key, value in label_counts.items()},
        "feature_group_counts": dict(sorted(engine_group_counts.items())),
        "finite_fraction": float(np.isfinite(x).sum()) / float(x.size),
        "temporary_tool_files_removed": True,
        "output_files": {
            str(final_outdir / path.name): sha256_file(path) for path in output_files
        },
    }
    manifest_path = outdir / "build_manifest.json"
    with manifest_path.open("w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print("status\tPASS", flush=True)
    print(f"input_sha256\t{input_sha}", flush=True)
    print(f"feature_engine_sha256\t{engine_sha}", flush=True)
    print(f"matrix_shape\t{x.shape[0]}x{x.shape[1]}", flush=True)
    print(f"finite_fraction\t{manifest['finite_fraction']}", flush=True)
    for split_name in ["train", "val", "test"]:
        print(f"{split_name}_rows\t{split_counts[split_name]}", flush=True)
    print(f"output_work_dir\t{outdir}", flush=True)


if __name__ == "__main__":
    main()
