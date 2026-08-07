#!/usr/bin/env python3
"""Formal DeepSHAP for the locked B. subtilis CNN201 seed-42 model."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
import warnings
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn


BASE = Path("/data/szhao_data/03_Bacterial")
BSUB_BASE = BASE / "species/bsubtilis"
ENGINE = BASE / "scripts/codex_train_cnn201_strict500_frozen_seed42_v1.py"
FROZEN_DIR = (
    BSUB_BASE
    / "results/model_input/shared_summit_201bp_stratified_matched_negative_v1"
    / "splits/block50kb_seed42_strict500_frozen"
)
FROZEN_TSV = FROZEN_DIR / "bsubtilis_posneg201.strict500_frozen.tsv"
MODEL_DIR = BSUB_BASE / "results/model_cnn/seqonly201_strict500_seed42_v1"
MODEL_PATH = MODEL_DIR / "best_model.pt"
PREDICTIONS_TSV = MODEL_DIR / "predictions_all_splits.tsv"
TRAINING_MANIFEST = MODEL_DIR / "bsubtilis_cnn_manifest.json"

ENGINE_SHA256 = "7f62980ae4cadd99e5041aec986dda9b9c520ff1c2da8ccfe5d97fe0a158203e"
FROZEN_SHA256 = "594ef6073c7a74ac9219c420a1064ceace300da9c2ad9df41c49fd3ab87ad0fc"
MODEL_SHA256 = "3d49dfc1c2efa8e20aa40e1ce629508242fb818d11970cac1ee6664f8959af33"
PREDICTIONS_SHA256 = "8ebd742b76ebe9ce771d3709fac9c3005d4e320d2e88df1c95b8e60f60ff7c32"

MODEL_SEED = 42
ANALYSIS_SEED = 42
BACKGROUND_SIZE = 100
BATCH_SIZE = 100
SEQUENCE_LENGTH = 201
RELATIVE_POSITIONS = np.arange(-100, 101, dtype=np.int16)
EXPECTED_ROWS = 44150
EXPECTED_SPLITS = {"train": 31005, "val": 6594, "test": 6551}
EXPECTED_POSITIVE_COUNTS = {"val": 3226, "test": 3381}
EXPECTED_TRAIN_NEGATIVES = 15564


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(payload: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def atomic_tsv(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, path)


def atomic_npz(path: Path, **arrays) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(tmp, path)


def load_engine():
    if sha256(ENGINE) != ENGINE_SHA256:
        raise RuntimeError("Locked CNN engine SHA256 changed")
    spec = importlib.util.spec_from_file_location("locked_cnn201_engine", ENGINE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class PauseLogitDifference(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)
        return (logits[:, 1] - logits[:, 0]).unsqueeze(1)


def normalize_shap_values(output, n_rows: int) -> np.ndarray:
    if isinstance(output, list):
        if len(output) != 1:
            raise RuntimeError(f"Unexpected SHAP output list length: {len(output)}")
        output = output[0]
    values = np.asarray(output)
    if values.shape == (n_rows, 4, SEQUENCE_LENGTH, 1):
        values = values[..., 0]
    elif values.shape == (1, n_rows, 4, SEQUENCE_LENGTH):
        values = values[0]
    if values.shape != (n_rows, 4, SEQUENCE_LENGTH):
        raise RuntimeError(f"Unexpected SHAP shape: {values.shape}")
    return np.asarray(values, dtype=np.float32)


def warning_counter(caught) -> Counter:
    return Counter((item.category.__name__, str(item.message)) for item in caught)


def pearson(left, right) -> float:
    left = np.asarray(left, dtype=float).reshape(-1)
    right = np.asarray(right, dtype=float).reshape(-1)
    if left.size != right.size or np.std(left) == 0 or np.std(right) == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def load_and_validate_inputs(engine):
    expected_hashes = {
        ENGINE: ENGINE_SHA256,
        FROZEN_TSV: FROZEN_SHA256,
        MODEL_PATH: MODEL_SHA256,
        PREDICTIONS_TSV: PREDICTIONS_SHA256,
    }
    for path, expected_hash in expected_hashes.items():
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"Required regular non-symlink input missing: {path}")
        observed = sha256(path)
        if observed != expected_hash:
            raise RuntimeError(f"Input SHA256 changed for {path}: {observed}")
    if not TRAINING_MANIFEST.is_file() or TRAINING_MANIFEST.is_symlink():
        raise RuntimeError("Training manifest missing or is a symlink")
    with TRAINING_MANIFEST.open(encoding="utf-8") as handle:
        training_manifest = json.load(handle)
    if training_manifest.get("status") != "PASS":
        raise RuntimeError("CNN training manifest is not PASS")
    if training_manifest.get("model_seed") != 42 or training_manifest.get("split_seed") != 42:
        raise RuntimeError("CNN manifest seed mismatch")
    if training_manifest.get("frozen_rows_sha256") != FROZEN_SHA256:
        raise RuntimeError("CNN manifest frozen-data hash mismatch")

    frozen = pd.read_csv(FROZEN_TSV, sep="\t", low_memory=False)
    predictions = pd.read_csv(PREDICTIONS_TSV, sep="\t", low_memory=False)
    if len(frozen) != EXPECTED_ROWS or len(predictions) != EXPECTED_ROWS:
        raise RuntimeError("Frozen data or predictions row count changed")
    if frozen["window_id"].duplicated().any() or predictions["window_id"].duplicated().any():
        raise RuntimeError("window_id is not unique")
    if not frozen["window_id"].astype(str).equals(predictions["window_id"].astype(str)):
        raise RuntimeError("Frozen data and prediction window order differ")
    for column in ("split", "y_binary", "chrom", "start", "end", "center_1based"):
        if not frozen[column].astype(str).equals(predictions[column].astype(str)):
            raise RuntimeError(f"Frozen data and predictions disagree: {column}")
    split_counts = frozen["split"].astype(str).value_counts().to_dict()
    if split_counts != EXPECTED_SPLITS:
        raise RuntimeError(f"Unexpected split counts: {split_counts}")
    if not (frozen["sequence"].astype(str).str.len() == SEQUENCE_LENGTH).all():
        raise RuntimeError("Not all sequences are 201 bp")
    alphabet = set("".join(frozen["sequence"].astype(str).tolist()))
    if not alphabet.issubset(set("ACGT")):
        raise RuntimeError(f"Unexpected sequence alphabet: {sorted(alphabet)}")
    positive_counts = {
        split_name: int(((frozen["split"] == split_name) & (frozen["y_binary"] == 1)).sum())
        for split_name in ("val", "test")
    }
    if positive_counts != EXPECTED_POSITIVE_COUNTS:
        raise RuntimeError(f"Unexpected positive counts: {positive_counts}")
    frozen.insert(0, "frozen_row_index", np.arange(EXPECTED_ROWS, dtype=np.int64))
    frozen.insert(0, "original_row_index", predictions["original_row_index"].astype(int).to_numpy())

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    if int(checkpoint.get("epoch", -1)) != 4:
        raise RuntimeError(f"Unexpected best epoch: {checkpoint.get('epoch')}")
    if checkpoint.get("frozen_dataset_sha256") != FROZEN_SHA256:
        raise RuntimeError("Model checkpoint frozen-data hash mismatch")
    model_parameters = checkpoint.get("model_parameters", {})
    expected_parameters = {
        "architecture": "SimpleCNN201",
        "model_seed": 42,
        "split_seed": 42,
        "conv1_filters": 128,
        "conv1_kernel": 8,
        "conv2_filters": 64,
        "conv2_kernel": 4,
    }
    for key, expected in expected_parameters.items():
        if model_parameters.get(key) != expected:
            raise RuntimeError(f"Model parameter mismatch for {key}")
    model = engine.SimpleCNN201()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return frozen, predictions, checkpoint, model


def select_background(frozen: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    candidates = frozen.index[
        (frozen["split"].astype(str) == "train")
        & (frozen["y_binary"].astype(int) == 0)
    ].to_numpy(dtype=np.int64)
    if len(candidates) != EXPECTED_TRAIN_NEGATIVES:
        raise RuntimeError(f"Unexpected train-negative count: {len(candidates)}")
    rng = np.random.default_rng(ANALYSIS_SEED)
    selected = np.sort(rng.choice(candidates, size=BACKGROUND_SIZE, replace=False))
    rows = frozen.iloc[selected].copy()
    if set(rows["split"].astype(str)) != {"train"} or set(rows["y_binary"].astype(int)) != {0}:
        raise RuntimeError("Background selection is not train-negative only")
    return selected, rows


def validate_resume_manifest(workdir: Path, selected: np.ndarray) -> None:
    manifest_path = workdir / "run_manifest_initial.json"
    payload = {
        "analysis": "formal DeepSHAP on all validation/test positive sequences",
        "species": "Bacillus subtilis 168",
        "model_seed": MODEL_SEED,
        "analysis_seed": ANALYSIS_SEED,
        "background_rule": "np.random.default_rng(42).choice(train negatives, 100, replace=False), sorted",
        "background_frozen_row_indices": selected.tolist(),
        "batch_size": BATCH_SIZE,
        "input_sha256": {
            str(ENGINE): ENGINE_SHA256,
            str(FROZEN_TSV): FROZEN_SHA256,
            str(MODEL_PATH): MODEL_SHA256,
            str(PREDICTIONS_TSV): PREDICTIONS_SHA256,
        },
    }
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing != payload:
            raise RuntimeError("Existing work directory manifest differs; refusing unsafe resume")
    else:
        atomic_json(payload, manifest_path)


def validate_chunk(path: Path, expected_ids: np.ndarray, expected_indices: np.ndarray) -> None:
    with np.load(path, allow_pickle=False) as saved:
        required = {
            "one_hot", "feature_shap_values", "additive_position_contributions",
            "observed_base_contributions", "frozen_row_indices", "window_ids",
            "cnn_pause_probability", "pause_logit_difference", "shap_sum_all_channels",
            "additivity_residual", "expected_value", "prediction_max_abs_error",
            "warning_count", "warning_categories", "warning_messages", "warning_multiplicities",
        }
        missing = required - set(saved.files)
        if missing:
            raise RuntimeError(f"Existing chunk lacks keys: {path}: {sorted(missing)}")
        n_rows = len(expected_ids)
        if saved["one_hot"].shape != (n_rows, 4, SEQUENCE_LENGTH):
            raise RuntimeError(f"Existing one-hot shape mismatch: {path}")
        if saved["feature_shap_values"].shape != (n_rows, 4, SEQUENCE_LENGTH):
            raise RuntimeError(f"Existing SHAP shape mismatch: {path}")
        if not np.array_equal(saved["window_ids"].astype(str), expected_ids.astype(str)):
            raise RuntimeError(f"Existing window IDs differ: {path}")
        if not np.array_equal(saved["frozen_row_indices"].astype(int), expected_indices.astype(int)):
            raise RuntimeError(f"Existing frozen row indices differ: {path}")
        if not np.isfinite(saved["feature_shap_values"]).all():
            raise RuntimeError(f"Non-finite SHAP values in {path}")


def compute_chunk(
    path: Path,
    rows: pd.DataFrame,
    model: nn.Module,
    wrapped_model: nn.Module,
    explainer,
    expected_value: float,
    prediction_lookup: pd.Series,
    engine,
) -> None:
    one_hot_np = engine.encode_sequences(rows["sequence"].astype(str).tolist())
    one_hot = torch.from_numpy(one_hot_np)
    with torch.no_grad():
        logits = wrapped_model(one_hot).numpy().reshape(-1)
        probabilities = torch.softmax(model(one_hot), dim=1)[:, 1].numpy()
    saved_scores = prediction_lookup.loc[rows["window_id"].astype(str)].to_numpy(dtype=float)
    prediction_error = float(np.max(np.abs(saved_scores - probabilities)))
    if prediction_error > 1e-6:
        raise RuntimeError(f"Prediction reconstruction failed for {path}: {prediction_error}")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        output = explainer.shap_values(one_hot, check_additivity=False)
    shap_values = normalize_shap_values(output, len(rows))
    if not np.isfinite(shap_values).all():
        raise RuntimeError(f"Non-finite DeepSHAP output: {path}")
    additive_position = shap_values.sum(axis=1)
    observed_base = (shap_values * one_hot_np).sum(axis=1)
    shap_sum = additive_position.sum(axis=1)
    residual = logits - expected_value - shap_sum
    counts = warning_counter(caught)
    atomic_npz(
        path,
        one_hot=one_hot_np.astype(np.float32),
        feature_shap_values=shap_values.astype(np.float32),
        additive_position_contributions=additive_position.astype(np.float32),
        observed_base_contributions=observed_base.astype(np.float32),
        frozen_row_indices=rows["frozen_row_index"].to_numpy(dtype=np.int64),
        window_ids=rows["window_id"].to_numpy(dtype=str),
        cnn_pause_probability=probabilities.astype(np.float32),
        pause_logit_difference=logits.astype(np.float32),
        shap_sum_all_channels=shap_sum.astype(np.float32),
        additivity_residual=residual.astype(np.float32),
        expected_value=np.asarray([expected_value], dtype=np.float32),
        prediction_max_abs_error=np.asarray([prediction_error], dtype=np.float64),
        warning_count=np.asarray([len(caught)], dtype=np.int32),
        warning_categories=np.asarray([key[0] for key in counts], dtype=str),
        warning_messages=np.asarray([key[1] for key in counts], dtype=str),
        warning_multiplicities=np.asarray(list(counts.values()), dtype=np.int32),
    )


def combine_chunks(
    split_name: str,
    rows: pd.DataFrame,
    chunk_paths: list[Path],
    workdir: Path,
    final_outdir: Path,
) -> tuple[dict, pd.DataFrame, dict]:
    array_keys = [
        "one_hot", "feature_shap_values", "additive_position_contributions",
        "observed_base_contributions", "frozen_row_indices", "window_ids",
        "cnn_pause_probability", "pause_logit_difference", "shap_sum_all_channels",
        "additivity_residual",
    ]
    collected = {key: [] for key in array_keys}
    warning_counts = Counter()
    prediction_errors = []
    expected_values = []
    for path in chunk_paths:
        with np.load(path, allow_pickle=False) as saved:
            for key in array_keys:
                collected[key].append(saved[key])
            prediction_errors.append(float(saved["prediction_max_abs_error"][0]))
            expected_values.append(float(saved["expected_value"][0]))
            for category, message, count in zip(
                saved["warning_categories"].astype(str),
                saved["warning_messages"].astype(str),
                saved["warning_multiplicities"].astype(int),
            ):
                warning_counts[(category, message)] += int(count)
    combined = {key: np.concatenate(values, axis=0) for key, values in collected.items()}
    if len(combined["window_ids"]) != EXPECTED_POSITIVE_COUNTS[split_name]:
        raise RuntimeError(f"Combined row count mismatch for {split_name}")
    if not np.array_equal(combined["window_ids"].astype(str), rows["window_id"].to_numpy(dtype=str)):
        raise RuntimeError(f"Combined window order mismatch for {split_name}")
    if not np.array_equal(combined["frozen_row_indices"], rows["frozen_row_index"].to_numpy(dtype=np.int64)):
        raise RuntimeError(f"Combined frozen indices mismatch for {split_name}")
    if max(expected_values) - min(expected_values) > 1e-7:
        raise RuntimeError(f"Expected value changed across {split_name} chunks")
    expected_value = expected_values[0]
    arrays_name = f"deepshap_{split_name}_positive_arrays.npz"
    atomic_npz(
        workdir / arrays_name,
        **combined,
        relative_positions=RELATIVE_POSITIONS,
        expected_value=np.asarray([expected_value], dtype=np.float32),
    )

    sample_columns = [
        "original_row_index", "frozen_row_index", "window_id", "split", "y_binary",
        "chrom", "start", "end", "strand", "center_1based", "event_id", "matched_positive_id",
    ]
    sample_frame = rows[sample_columns].reset_index(drop=True).copy()
    sample_frame["cnn_pause_probability"] = combined["cnn_pause_probability"]
    sample_frame["pause_logit_difference"] = combined["pause_logit_difference"]
    sample_frame["shap_sum_all_channels"] = combined["shap_sum_all_channels"]
    sample_frame["expected_value"] = expected_value
    sample_frame["additivity_residual"] = combined["additivity_residual"]
    atomic_tsv(sample_frame, workdir / f"deepshap_{split_name}_positive_sample_qc.tsv")

    additive_position = combined["additive_position_contributions"]
    observed_base = combined["observed_base_contributions"]
    position_frame = pd.DataFrame({
        "relative_position": RELATIVE_POSITIONS,
        "mean_additive_contribution": additive_position.mean(axis=0),
        "mean_abs_additive_contribution": np.abs(additive_position).mean(axis=0),
        "additive_positive_fraction": (additive_position > 0).mean(axis=0),
        "mean_observed_base_contribution": observed_base.mean(axis=0),
        "mean_abs_observed_base_contribution": np.abs(observed_base).mean(axis=0),
        "observed_base_positive_fraction": (observed_base > 0).mean(axis=0),
    })
    atomic_tsv(position_frame, workdir / f"deepshap_{split_name}_positive_position_summary.tsv")
    warning_frame = pd.DataFrame(
        [
            {"split": split_name, "warning_category": key[0], "warning_message": key[1], "count": count}
            for key, count in sorted(warning_counts.items())
        ],
        columns=["split", "warning_category", "warning_message", "count"],
    )
    atomic_tsv(warning_frame, workdir / f"deepshap_{split_name}_warning_summary.tsv")
    residual = combined["additivity_residual"].astype(float)
    qc = {
        "split": split_name,
        "n_positive": int(len(rows)),
        "n_chunks": int(len(chunk_paths)),
        "prediction_max_abs_error": float(max(prediction_errors)),
        "expected_value": float(expected_value),
        "mean_abs_additivity_residual": float(np.mean(np.abs(residual))),
        "max_abs_additivity_residual": float(np.max(np.abs(residual))),
        "mean_cnn_pause_probability": float(np.mean(combined["cnn_pause_probability"])),
        "median_cnn_pause_probability": float(np.median(combined["cnn_pause_probability"])),
        "warning_count": int(sum(warning_counts.values())),
        "arrays_file": str(final_outdir / arrays_name),
    }
    qc["status"] = (
        "pass"
        if qc["prediction_max_abs_error"] <= 1e-6
        and qc["mean_abs_additivity_residual"] <= 1e-3
        and qc["max_abs_additivity_residual"] <= 1e-2
        else "review"
    )
    atomic_json(qc, workdir / f"deepshap_{split_name}_qc.json")
    return combined, position_frame, qc


def save_comparison_plot(val_position: pd.DataFrame, test_position: pd.DataFrame, workdir: Path) -> None:
    positions = val_position["relative_position"].to_numpy()
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True)
    axes[0].plot(positions, val_position["mean_additive_contribution"], color="#007f73", linewidth=1.5, label="Validation positives")
    axes[0].plot(positions, test_position["mean_additive_contribution"], color="#c55b5b", linewidth=1.3, label="Test positives")
    axes[0].axhline(0, color="#888888", linewidth=0.8)
    axes[0].axvline(0, color="#444444", linewidth=0.9, linestyle="--")
    axes[0].set_ylabel("Mean additive contribution")
    axes[0].legend(frameon=False)
    axes[1].plot(positions, val_position["mean_abs_additive_contribution"], color="#365c75", linewidth=1.5, label="Validation positives")
    axes[1].plot(positions, test_position["mean_abs_additive_contribution"], color="#d17b36", linewidth=1.3, label="Test positives")
    axes[1].axvline(0, color="#444444", linewidth=0.9, linestyle="--")
    axes[1].set_ylabel("Mean absolute contribution")
    axes[1].set_xlabel("Position relative to shared summit (bp)")
    axes[1].legend(frameon=False)
    fig.suptitle("B. subtilis formal DeepSHAP: validation and test positive sequences")
    fig.tight_layout()
    fig.savefig(workdir / "deepshap_formal_val_test_position_comparison.png", dpi=220)
    fig.savefig(workdir / "deepshap_formal_val_test_position_comparison.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--final-outdir", required=True, type=Path)
    args = parser.parse_args()
    workdir = args.workdir.resolve()
    final_outdir = args.final_outdir.resolve()
    if workdir.parent != MODEL_DIR.resolve() or final_outdir.parent != MODEL_DIR.resolve():
        raise RuntimeError("DeepSHAP output escaped locked B. subtilis model directory")
    if workdir.name != "deepshap_formal_val_test_v1.work":
        raise RuntimeError(f"Unexpected work directory name: {workdir.name}")
    if final_outdir.name != "deepshap_formal_val_test_v1":
        raise RuntimeError(f"Unexpected final directory name: {final_outdir.name}")
    if final_outdir.exists():
        raise FileExistsError(f"Refusing to overwrite completed output: {final_outdir}")
    if workdir.exists() and workdir.is_symlink():
        raise RuntimeError("Refusing symlink work directory")
    workdir.mkdir(mode=0o750, exist_ok=True)
    chunk_dir = workdir / "chunks"
    chunk_dir.mkdir(mode=0o750, exist_ok=True)

    engine = load_engine()
    engine.set_seed(ANALYSIS_SEED)
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))))
    frozen, predictions, checkpoint, model = load_and_validate_inputs(engine)
    selected_indices, background_rows = select_background(frozen)
    validate_resume_manifest(workdir, selected_indices)
    background_np = engine.encode_sequences(background_rows["sequence"].astype(str).tolist())
    background = torch.from_numpy(background_np)
    wrapped_model = PauseLogitDifference(model)
    wrapped_model.eval()
    with torch.no_grad():
        background_logits = wrapped_model(background).numpy().reshape(-1)
        background_probabilities = torch.softmax(model(background), dim=1)[:, 1].numpy()
    explainer = shap.DeepExplainer(wrapped_model, background)
    expected_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    expected_value_error = abs(expected_value - float(background_logits.mean()))
    if expected_value_error > 1e-5:
        raise RuntimeError("DeepSHAP expected value differs from background mean logit")
    prediction_lookup = predictions.set_index("window_id")["cnn_score"]
    background_error = float(np.max(np.abs(
        prediction_lookup.loc[background_rows["window_id"].astype(str)].to_numpy(dtype=float)
        - background_probabilities
    )))
    if background_error > 1e-6:
        raise RuntimeError("Background predictions do not reproduce saved CNN scores")

    background_output = background_rows[
        ["original_row_index", "frozen_row_index", "window_id", "split", "y_binary", "chrom", "start", "end", "strand", "center_1based"]
    ].reset_index(drop=True)
    background_output.insert(0, "formal_role", "background_train_negative")
    background_output.insert(1, "selection_rule", "default_rng42_choice100_sorted")
    atomic_tsv(background_output, workdir / "deepshap_formal_background_selection.tsv")

    print("BSUB_FORMAL_DEEPSHAP_START", flush=True)
    print(f"model\t{MODEL_PATH}", flush=True)
    print(f"best_epoch\t{checkpoint['epoch']}", flush=True)
    print(f"background\ttrain negatives default_rng(42) n={len(background_rows)}", flush=True)
    print(f"expected_value\t{expected_value:.10g}", flush=True)
    print(f"batch_size\t{BATCH_SIZE}", flush=True)

    split_outputs = {}
    for split_name in ("val", "test"):
        rows = frozen.loc[
            (frozen["split"].astype(str) == split_name)
            & (frozen["y_binary"].astype(int) == 1)
        ].copy()
        if len(rows) != EXPECTED_POSITIVE_COUNTS[split_name]:
            raise RuntimeError(f"Unexpected {split_name} positive count")
        chunk_paths = []
        n_chunks = (len(rows) + BATCH_SIZE - 1) // BATCH_SIZE
        print(f"split_start\t{split_name}\tn={len(rows)}\tchunks={n_chunks}", flush=True)
        for chunk_index, start in enumerate(range(0, len(rows), BATCH_SIZE)):
            end = min(start + BATCH_SIZE, len(rows))
            chunk_rows = rows.iloc[start:end].copy()
            chunk_path = chunk_dir / f"{split_name}_positive_chunk_{chunk_index:04d}.npz"
            if chunk_path.exists():
                validate_chunk(
                    chunk_path,
                    chunk_rows["window_id"].to_numpy(dtype=str),
                    chunk_rows["frozen_row_index"].to_numpy(dtype=np.int64),
                )
                action = "resumed"
            else:
                compute_chunk(
                    chunk_path, chunk_rows, model, wrapped_model, explainer,
                    expected_value, prediction_lookup, engine,
                )
                action = "computed"
            chunk_paths.append(chunk_path)
            print(f"chunk\t{split_name}\t{chunk_index + 1}/{n_chunks}\trows={start}:{end}\t{action}", flush=True)
        split_outputs[split_name] = combine_chunks(split_name, rows, chunk_paths, workdir, final_outdir)
        print(f"split_done\t{split_name}\tstatus={split_outputs[split_name][2]['status']}", flush=True)

    _, val_position, val_qc = split_outputs["val"]
    _, test_position, test_qc = split_outputs["test"]
    save_comparison_plot(val_position, test_position, workdir)
    val_abs = val_position["mean_abs_additive_contribution"].to_numpy()
    test_abs = test_position["mean_abs_additive_contribution"].to_numpy()
    val_signed = val_position["mean_additive_contribution"].to_numpy()
    test_signed = test_position["mean_additive_contribution"].to_numpy()
    top20_val = set(np.argsort(val_abs)[-20:].tolist())
    top20_test = set(np.argsort(test_abs)[-20:].tolist())
    comparison = pd.DataFrame({
        "relative_position": RELATIVE_POSITIONS,
        "val_mean_additive_contribution": val_signed,
        "test_mean_additive_contribution": test_signed,
        "val_mean_abs_additive_contribution": val_abs,
        "test_mean_abs_additive_contribution": test_abs,
        "val_top20": [index in top20_val for index in range(SEQUENCE_LENGTH)],
        "test_top20": [index in top20_test for index in range(SEQUENCE_LENGTH)],
    })
    atomic_tsv(comparison, workdir / "deepshap_formal_val_test_position_comparison.tsv")
    formal_qc = {
        "status": "pass" if val_qc["status"] == "pass" and test_qc["status"] == "pass" else "review",
        "species": "Bacillus subtilis 168",
        "model_seed": MODEL_SEED,
        "analysis_seed": ANALYSIS_SEED,
        "model_path": str(MODEL_PATH),
        "model_sha256": MODEL_SHA256,
        "frozen_dataset": str(FROZEN_TSV),
        "frozen_dataset_sha256": FROZEN_SHA256,
        "background_source": "100 train negatives; exact E. coli pilot algorithm default_rng(42) choice without replacement then sort",
        "n_background": BACKGROUND_SIZE,
        "background_mean_pause_probability": float(np.mean(background_probabilities)),
        "background_mean_logit_difference": float(background_logits.mean()),
        "expected_value": expected_value,
        "expected_value_error": expected_value_error,
        "background_prediction_max_abs_error": background_error,
        "batch_size": BATCH_SIZE,
        "validation": val_qc,
        "test": test_qc,
        "signed_position_profile_pearson_val_vs_test": pearson(val_signed, test_signed),
        "absolute_position_profile_pearson_val_vs_test": pearson(val_abs, test_abs),
        "top20_position_overlap_count": int(len(top20_val & top20_test)),
        "top20_position_overlap_fraction": float(len(top20_val & top20_test) / 20),
        "python": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "shap_version": shap.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "output_dir": str(final_outdir),
    }
    atomic_json(formal_qc, workdir / "deepshap_formal_qc_summary.json")
    main_outputs = [
        workdir / "deepshap_formal_background_selection.tsv",
        workdir / "deepshap_val_positive_arrays.npz",
        workdir / "deepshap_test_positive_arrays.npz",
        workdir / "deepshap_val_positive_position_summary.tsv",
        workdir / "deepshap_test_positive_position_summary.tsv",
        workdir / "deepshap_formal_val_test_position_comparison.tsv",
        workdir / "deepshap_formal_val_test_position_comparison.png",
        workdir / "deepshap_formal_val_test_position_comparison.pdf",
        workdir / "deepshap_formal_qc_summary.json",
    ]
    for path in main_outputs:
        if not path.is_file():
            raise RuntimeError(f"Missing final DeepSHAP output: {path}")
    output_manifest = {
        "status": formal_qc["status"],
        "species": "Bacillus subtilis 168",
        "model_seed": MODEL_SEED,
        "analysis_seed": ANALYSIS_SEED,
        "n_background": BACKGROUND_SIZE,
        "validation_positive": EXPECTED_POSITIVE_COUNTS["val"],
        "test_positive": EXPECTED_POSITIVE_COUNTS["test"],
        "chunk_count": len(list(chunk_dir.glob("*.npz"))),
        "input_sha256": {
            str(FROZEN_TSV): FROZEN_SHA256,
            str(MODEL_PATH): MODEL_SHA256,
            str(PREDICTIONS_TSV): PREDICTIONS_SHA256,
            str(ENGINE): ENGINE_SHA256,
        },
        "output_sha256": {path.name: sha256(path) for path in main_outputs},
    }
    atomic_json(output_manifest, workdir / "deepshap_manifest.json")
    (workdir / "FORMAL_DEEPSHAP_COMPLETE").write_text("PASS\n", encoding="utf-8")
    if formal_qc["status"] != "pass":
        raise RuntimeError("Formal DeepSHAP QC status is review; refusing finalization")
    if final_outdir.exists():
        raise FileExistsError(f"Final output appeared during run: {final_outdir}")
    os.replace(workdir, final_outdir)
    print("BSUB_FORMAL_DEEPSHAP_DONE", flush=True)
    print(f"status\t{formal_qc['status']}", flush=True)
    print(f"val_n\t{val_qc['n_positive']}", flush=True)
    print(f"test_n\t{test_qc['n_positive']}", flush=True)
    print(f"val_test_abs_position_pearson\t{formal_qc['absolute_position_profile_pearson_val_vs_test']:.8f}", flush=True)
    print(f"top20_position_overlap\t{formal_qc['top20_position_overlap_count']}/20", flush=True)
    print(f"output_dir\t{final_outdir}", flush=True)


if __name__ == "__main__":
    main()
