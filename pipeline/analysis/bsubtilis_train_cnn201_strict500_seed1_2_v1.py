#!/usr/bin/env python3

import argparse
import json
import os
from pathlib import Path

import pandas as pd

import bsubtilis_train_cnn201_strict500_seed42_v1 as base


EXPECTED_SPLIT_COUNTS = {"train": 31005, "val": 6594, "test": 6551}


def atomic_json(payload, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def validate_and_finalize(workdir, final_outdir, model_seed):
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

    predictions_path = workdir / "predictions_all_splits.tsv"
    predictions = pd.read_csv(predictions_path, sep="\t")
    if len(predictions) != base.EXPECTED_ROWS:
        raise RuntimeError("CNN prediction row count changed")
    if predictions["cnn_score"].isna().any():
        raise RuntimeError("CNN predictions contain missing scores")
    if not predictions["cnn_score"].between(0.0, 1.0).all():
        raise RuntimeError("CNN predictions fall outside [0,1]")

    metadata_path = workdir / "run_metadata.json"
    with open(metadata_path) as handle:
        metadata = json.load(handle)
    parameters = metadata.get("model_parameters", {})
    if parameters.get("model_seed") != model_seed:
        raise RuntimeError("CNN model seed metadata changed")
    if parameters.get("split_seed") != 42:
        raise RuntimeError("CNN split seed metadata changed")
    if metadata.get("test_used_for_training_or_early_stopping") is not False:
        raise RuntimeError("Test-set isolation metadata failed")

    metadata["metrics_file"] = str(final_outdir / "metrics.tsv")
    metadata["predictions_file"] = str(
        final_outdir / "predictions_all_splits.tsv"
    )
    metadata["species"] = "Bacillus subtilis 168"
    metadata["training_engine"] = str(base.ENGINE)
    metadata["training_engine_sha256"] = base.ENGINE_SHA256
    metadata["output_finalized_atomically"] = True
    atomic_json(metadata, metadata_path)

    wrapper_manifest = {
        "status": "PASS",
        "species": "Bacillus subtilis 168",
        "model": "SimpleCNN201",
        "model_seed": model_seed,
        "split_seed": 42,
        "strict_distance_bp": 500,
        "frozen_rows": base.EXPECTED_ROWS,
        "frozen_rows_sha256": base.FROZEN_ROWS_SHA256,
        "training_engine": str(base.ENGINE),
        "training_engine_sha256": base.ENGINE_SHA256,
        "test_used_for_training_or_early_stopping": False,
        "final_output_directory": str(final_outdir),
        "metrics_sha256": base.sha256_file(workdir / "metrics.tsv"),
        "predictions_sha256": base.sha256_file(predictions_path),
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

    model_seed = int(os.environ["CNN_MODEL_SEED"])
    if model_seed not in {1, 2}:
        raise ValueError(f"Expected CNN_MODEL_SEED 1 or 2, got {model_seed}")

    expected_parent = base.BSUB_BASE / "results/model_cnn"
    workdir = args.workdir.resolve()
    final_outdir = args.final_outdir.resolve()
    expected_final_name = f"seqonly201_strict500_seed{model_seed}_v1"
    expected_work_prefix = f"{expected_final_name}.work_"
    if workdir.parent != expected_parent or final_outdir.parent != expected_parent:
        raise RuntimeError("Output directories are outside the approved model_cnn root")
    if not workdir.name.startswith(expected_work_prefix):
        raise RuntimeError("Unexpected CNN work-directory name")
    if final_outdir.name != expected_final_name:
        raise RuntimeError("Unexpected CNN final-directory name")
    if workdir.exists() or final_outdir.exists():
        raise FileExistsError("CNN work or final output already exists")

    engine = base.load_engine()
    frozen, manifest = base.load_and_validate_frozen()
    engine.FROZEN_ROWS_TSV = base.FROZEN_ROWS
    engine.FREEZE_MANIFEST_JSON = base.FREEZE_MANIFEST
    engine.OUTDIR = workdir
    engine.MODEL_SEED = model_seed
    engine.SPLIT_SEED = 42
    engine.train_cnn(frozen, manifest)
    validate_and_finalize(workdir, final_outdir, model_seed)


if __name__ == "__main__":
    main()
