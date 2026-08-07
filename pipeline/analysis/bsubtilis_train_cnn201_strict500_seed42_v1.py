#!/usr/bin/env python3

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pandas as pd


BASE = Path("/data/szhao_data/03_Bacterial")
BSUB_BASE = BASE / "species/bsubtilis"
ENGINE = BASE / "scripts/codex_train_cnn201_strict500_frozen_seed42_v1.py"
ENGINE_SHA256 = "7f62980ae4cadd99e5041aec986dda9b9c520ff1c2da8ccfe5d97fe0a158203e"

FROZEN_DIR = (
    BSUB_BASE
    / "results/model_input/shared_summit_201bp_stratified_matched_negative_v1"
    / "splits/block50kb_seed42_strict500_frozen"
)
FROZEN_ROWS = FROZEN_DIR / "bsubtilis_posneg201.strict500_frozen.tsv"
FROZEN_IDS = FROZEN_DIR / "strict500_retained_window_ids.tsv"
FREEZE_MANIFEST = FROZEN_DIR / "freeze_manifest.json"
FROZEN_ROWS_SHA256 = "594ef6073c7a74ac9219c420a1064ceace300da9c2ad9df41c49fd3ab87ad0fc"

EXPECTED_ROWS = 44150
EXPECTED_LABEL_COUNTS = {0: 22102, 1: 22048}
EXPECTED_SPLIT_COUNTS = {"train": 31005, "val": 6594, "test": 6551}
EXPECTED_BLOCK_COUNTS = {"train": 60, "val": 13, "test": 12}
EXPECTED_MIN_DISTANCE = 508
REQUIRED_COLUMNS = {
    "window_id",
    "sequence",
    "y_binary",
    "chrom",
    "start",
    "end",
    "center_1based",
    "genomic_block_id",
    "split",
    "split_seed",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(payload, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def load_engine():
    if sha256_file(ENGINE) != ENGINE_SHA256:
        raise RuntimeError("The locked E. coli CNN engine SHA256 changed")
    spec = importlib.util.spec_from_file_location("ecoli_cnn201_engine", ENGINE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_and_validate_frozen():
    for path in (FROZEN_ROWS, FROZEN_IDS, FREEZE_MANIFEST):
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.is_symlink():
            raise RuntimeError(f"Refusing symlink input: {path}")

    observed_sha = sha256_file(FROZEN_ROWS)
    if observed_sha != FROZEN_ROWS_SHA256:
        raise RuntimeError(
            f"Frozen input SHA256 changed: {observed_sha}"
        )

    frozen = pd.read_csv(FROZEN_ROWS, sep="\t")
    ids = pd.read_csv(FROZEN_IDS, sep="\t")
    with open(FREEZE_MANIFEST) as handle:
        manifest = json.load(handle)

    missing = sorted(REQUIRED_COLUMNS - set(frozen.columns))
    if missing:
        raise RuntimeError(f"Missing frozen columns: {missing}")
    if len(frozen) != EXPECTED_ROWS or len(ids) != EXPECTED_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_ROWS} frozen rows; observed "
            f"frozen={len(frozen)}, ids={len(ids)}"
        )
    if frozen["window_id"].duplicated().any():
        raise RuntimeError("Frozen window_id values are not unique")
    if not frozen["window_id"].astype(str).equals(
        ids["window_id"].astype(str)
    ):
        raise RuntimeError("Frozen TSV and retained-ID TSV order differ")
    for column in ("split", "y_binary", "genomic_block_id"):
        if not frozen[column].astype(str).equals(ids[column].astype(str)):
            raise RuntimeError(f"Frozen TSV and retained IDs disagree: {column}")
    if "original_row_index" in frozen.columns:
        raise RuntimeError("Unexpected existing original_row_index column")
    frozen.insert(
        0,
        "original_row_index",
        ids["original_row_index"].astype(int).to_numpy(),
    )

    label_counts = frozen["y_binary"].astype(int).value_counts().to_dict()
    split_counts = frozen["split"].astype(str).value_counts().to_dict()
    block_counts = (
        frozen.groupby("split")["genomic_block_id"].nunique().to_dict()
    )
    if label_counts != EXPECTED_LABEL_COUNTS:
        raise RuntimeError(f"Unexpected label counts: {label_counts}")
    if split_counts != EXPECTED_SPLIT_COUNTS:
        raise RuntimeError(f"Unexpected split counts: {split_counts}")
    if block_counts != EXPECTED_BLOCK_COUNTS:
        raise RuntimeError(f"Unexpected block counts: {block_counts}")
    if frozen.groupby("genomic_block_id")["split"].nunique().max() != 1:
        raise RuntimeError("At least one 50 kb block crosses splits")
    if set(frozen["split_seed"].astype(int)) != {42}:
        raise RuntimeError("Split seed is not exactly 42")
    if not bool((frozen["sequence"].astype(str).str.len() == 201).all()):
        raise RuntimeError("Not all sequences are exactly 201 bp")
    alphabet = set("".join(frozen["sequence"].astype(str).tolist()))
    if not alphabet.issubset(set("ACGT")):
        raise RuntimeError(f"Unexpected sequence characters: {sorted(alphabet)}")

    if manifest.get("status") != "PASS":
        raise RuntimeError("Frozen manifest status is not PASS")
    if manifest.get("strict_rows") != EXPECTED_ROWS:
        raise RuntimeError("Frozen manifest row count changed")
    if manifest.get("split_seed") != 42:
        raise RuntimeError("Frozen manifest split seed changed")
    if manifest.get("strict_distance_bp") != 500:
        raise RuntimeError("Frozen manifest strict distance changed")
    if (
        manifest.get("cross_split_min_center_distance_bp")
        != EXPECTED_MIN_DISTANCE
    ):
        raise RuntimeError("Frozen manifest minimum distance changed")
    if manifest.get("cross_split_pairs_le_500_after_filter") != 0:
        raise RuntimeError("Frozen manifest reports cross-split leakage")
    manifest_sha = manifest.get("frozen_files", {}).get(str(FROZEN_ROWS))
    if manifest_sha != observed_sha:
        raise RuntimeError("Frozen TSV SHA256 disagrees with manifest")

    print("BSUB_FROZEN_VALIDATED", flush=True)
    print(f"frozen_rows\t{len(frozen)}", flush=True)
    print(f"frozen_rows_sha256\t{observed_sha}", flush=True)
    print(f"split_counts\t{split_counts}", flush=True)
    print(f"label_counts\t{label_counts}", flush=True)
    return frozen, manifest


def validate_and_finalize(engine, workdir, final_outdir):
    required = (
        "TRAINING_COMPLETE",
        "best_model.pt",
        "last_checkpoint.pt",
        "metrics.tsv",
        "predictions_all_splits.tsv",
        "run_metadata.json",
        "run_metadata_initial.json",
        "training_history.tsv",
    )
    missing = [name for name in required if not (workdir / name).is_file()]
    if missing:
        raise RuntimeError(f"Missing CNN outputs: {missing}")

    metrics = pd.read_csv(workdir / "metrics.tsv", sep="\t")
    if metrics["split"].astype(str).tolist() != ["train", "val", "test"]:
        raise RuntimeError("CNN metrics have unexpected split order")
    observed_counts = dict(
        zip(metrics["split"].astype(str), metrics["n"].astype(int))
    )
    if observed_counts != EXPECTED_SPLIT_COUNTS:
        raise RuntimeError(f"CNN metric counts changed: {observed_counts}")
    predictions = pd.read_csv(workdir / "predictions_all_splits.tsv", sep="\t")
    if len(predictions) != EXPECTED_ROWS:
        raise RuntimeError("CNN prediction row count changed")
    if predictions["cnn_score"].isna().any():
        raise RuntimeError("CNN predictions contain missing scores")
    if not predictions["cnn_score"].between(0.0, 1.0).all():
        raise RuntimeError("CNN predictions fall outside [0,1]")

    metadata_path = workdir / "run_metadata.json"
    with open(metadata_path) as handle:
        metadata = json.load(handle)
    parameters = metadata.get("model_parameters", {})
    if parameters.get("model_seed") != 42 or parameters.get("split_seed") != 42:
        raise RuntimeError("CNN seed metadata changed")
    if metadata.get("test_used_for_training_or_early_stopping") is not False:
        raise RuntimeError("Test-set isolation metadata failed")
    metadata["metrics_file"] = str(final_outdir / "metrics.tsv")
    metadata["predictions_file"] = str(
        final_outdir / "predictions_all_splits.tsv"
    )
    metadata["species"] = "Bacillus subtilis 168"
    metadata["training_engine"] = str(ENGINE)
    metadata["training_engine_sha256"] = ENGINE_SHA256
    metadata["output_finalized_atomically"] = True
    atomic_json(metadata, metadata_path)

    wrapper_manifest = {
        "status": "PASS",
        "species": "Bacillus subtilis 168",
        "model": "SimpleCNN201",
        "model_seed": 42,
        "split_seed": 42,
        "strict_distance_bp": 500,
        "frozen_rows": EXPECTED_ROWS,
        "frozen_rows_sha256": FROZEN_ROWS_SHA256,
        "training_engine": str(ENGINE),
        "training_engine_sha256": ENGINE_SHA256,
        "test_used_for_training_or_early_stopping": False,
        "final_output_directory": str(final_outdir),
        "metrics_sha256": sha256_file(workdir / "metrics.tsv"),
        "predictions_sha256": sha256_file(
            workdir / "predictions_all_splits.tsv"
        ),
    }
    atomic_json(wrapper_manifest, workdir / "bsubtilis_cnn_manifest.json")

    if final_outdir.exists():
        raise FileExistsError(final_outdir)
    os.replace(workdir, final_outdir)
    print(f"BSUB_CNN_FINALIZED\t{final_outdir}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--final-outdir", type=Path, required=True)
    args = parser.parse_args()

    expected_parent = BSUB_BASE / "results/model_cnn"
    workdir = args.workdir.resolve()
    final_outdir = args.final_outdir.resolve()
    if workdir.parent != expected_parent or final_outdir.parent != expected_parent:
        raise RuntimeError("Output directories are outside the approved model_cnn root")
    if not workdir.name.startswith("seqonly201_strict500_seed42_v1.work_"):
        raise RuntimeError("Unexpected CNN work-directory name")
    if final_outdir.name != "seqonly201_strict500_seed42_v1":
        raise RuntimeError("Unexpected CNN final-directory name")
    if workdir.exists() or final_outdir.exists():
        raise FileExistsError("CNN work or final output already exists")

    engine = load_engine()
    frozen, manifest = load_and_validate_frozen()
    engine.FROZEN_ROWS_TSV = FROZEN_ROWS
    engine.FREEZE_MANIFEST_JSON = FREEZE_MANIFEST
    engine.OUTDIR = workdir
    engine.MODEL_SEED = 42
    engine.SPLIT_SEED = 42
    engine.train_cnn(frozen, manifest)
    validate_and_finalize(engine, workdir, final_outdir)


if __name__ == "__main__":
    main()
