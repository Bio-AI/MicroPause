#!/usr/bin/env python3
"""Bidirectional cross-species DeepSHAP for locked CNN201 seed-42 models."""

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

import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn


BASE = Path("/data/szhao_data/03_Bacterial")
BSUB_BASE = BASE / "species/bsubtilis"
ENGINE = BASE / "scripts/codex_train_cnn201_strict500_frozen_seed42_v1.py"
ENGINE_SHA256 = "7f62980ae4cadd99e5041aec986dda9b9c520ff1c2da8ccfe5d97fe0a158203e"
CROSS_PREDICTIONS = (
    BSUB_BASE
    / "results/cross_species_prediction/rf_lr_cnn_strict500_frozen_v1"
    / "predictions_long.tsv.gz"
)
CROSS_PREDICTIONS_SHA256 = "ba29c938e1c4bc588ced81fcc4bb29a63ff7f30536630c8d7b579ca973e29697"
OUTROOT = (
    BSUB_BASE
    / "results/cross_species_cnn_interpretation"
    / "deepshap_bidirectional_seed42_v1"
)

MODEL_SEED = 42
ANALYSIS_SEED = 42
BACKGROUND_SIZE = 100
BATCH_SIZE = 100
SEQUENCE_LENGTH = 201
RELATIVE_POSITIONS = np.arange(-100, 101, dtype=np.int16)

CONFIGS = (
    {
        "direction": "ecoli_to_bsubtilis",
        "source_species": "ecoli",
        "target_species": "bsubtilis",
        "target_label": "Bacillus subtilis 168",
        "source_model": BASE / "results/model_cnn/seqonly201_strict500_seed42_v1/best_model.pt",
        "source_model_sha256": "934e5d9678be036f2585dcef91679c889adee15dcd452da31411129ca0151ea4",
        "target_frozen": (
            BSUB_BASE
            / "results/model_input/shared_summit_201bp_stratified_matched_negative_v1"
            / "splits/block50kb_seed42_strict500_frozen"
            / "bsubtilis_posneg201.strict500_frozen.tsv"
        ),
        "target_frozen_sha256": "594ef6073c7a74ac9219c420a1064ceace300da9c2ad9df41c49fd3ab87ad0fc",
        "target_native_background": (
            BSUB_BASE
            / "results/model_cnn/seqonly201_strict500_seed42_v1"
            / "deepshap_formal_val_test_v1/deepshap_formal_background_selection.tsv"
        ),
        "target_native_background_sha256": "b4d7139b587cf01a84450b23aa470bbf97bb9e3cc7887ab352c3b717698cc7a0",
        "target_native_val_position": (
            BSUB_BASE
            / "results/model_cnn/seqonly201_strict500_seed42_v1"
            / "deepshap_formal_val_test_v1/deepshap_val_positive_position_summary.tsv"
        ),
        "target_native_val_position_sha256": "10029bf3dad6caad3d1f423a643cfd2f2a58a4364ffcdcfd747a795bd9ad9a3d",
        "target_native_test_position": (
            BSUB_BASE
            / "results/model_cnn/seqonly201_strict500_seed42_v1"
            / "deepshap_formal_val_test_v1/deepshap_test_positive_position_summary.tsv"
        ),
        "target_native_test_position_sha256": "a17bfbd2dcd32e10da655fbe9f0f8ca4645c629f357fdfede620091cb35c1dbc",
        "expected_rows": 44150,
        "expected_splits": {"train": 31005, "val": 6594, "test": 6551},
        "expected_positive": {"val": 3226, "test": 3381},
    },
    {
        "direction": "bsubtilis_to_ecoli",
        "source_species": "bsubtilis",
        "target_species": "ecoli",
        "target_label": "Escherichia coli MG1655",
        "source_model": (
            BSUB_BASE / "results/model_cnn/seqonly201_strict500_seed42_v1/best_model.pt"
        ),
        "source_model_sha256": "3d49dfc1c2efa8e20aa40e1ce629508242fb818d11970cac1ee6664f8959af33",
        "target_frozen": (
            BASE
            / "results/model_input/shared_summit_201bp_stratified_all_negative_v1"
            / "splits/block50kb_seed42_strict500_frozen"
            / "ecoli_posneg201.strict500_frozen.tsv"
        ),
        "target_frozen_sha256": "343cb98d28e41187809de0590b5ce0ce1204cba1315d8a94c7db7ccd44ce31d5",
        "target_native_background": (
            BASE
            / "results/model_cnn/seqonly201_strict500_seed42_v1"
            / "deepshap_formal_val_test_v1/deepshap_formal_background_selection.tsv"
        ),
        "target_native_background_sha256": "fe0e6e1321593e7152a1e85bade6480b8f1c3a4fa84718081d3e8a7ec7f83b7d",
        "target_native_val_position": (
            BASE
            / "results/model_cnn/seqonly201_strict500_seed42_v1"
            / "deepshap_formal_val_test_v1/deepshap_val_positive_position_summary.tsv"
        ),
        "target_native_val_position_sha256": "536f7054a7492e6c83aa212dc350c61175fddc4a0b6428e2417b538bf404b595",
        "target_native_test_position": (
            BASE
            / "results/model_cnn/seqonly201_strict500_seed42_v1"
            / "deepshap_formal_val_test_v1/deepshap_test_positive_position_summary.tsv"
        ),
        "target_native_test_position_sha256": "865e90b17827854a2edf6528a30c35fac07eec5c1ca2ad90b5cd49697bfbfb66",
        "expected_rows": 69726,
        "expected_splits": {"train": 49065, "val": 10196, "test": 10465},
        "expected_positive": {"val": 5241, "test": 5190},
    },
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def atomic_tsv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, sep="\t", index=False)
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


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


def top_position_overlap(left: np.ndarray, right: np.ndarray, n: int = 20) -> int:
    left_top = set(np.argsort(np.asarray(left))[-n:].tolist())
    right_top = set(np.argsort(np.asarray(right))[-n:].tolist())
    return len(left_top & right_top)


def center_fraction(values: np.ndarray, radius: int) -> float:
    values = np.asarray(values, dtype=float)
    denominator = float(values.sum())
    if denominator <= 0:
        return float("nan")
    return float(values[np.abs(RELATIVE_POSITIONS) <= radius].sum() / denominator)


def validate_regular(path: Path, expected_hash: str) -> None:
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f"Required regular non-symlink input missing: {path}")
    observed = sha256(path)
    if observed != expected_hash:
        raise RuntimeError(f"Input SHA256 changed for {path}: {observed}")


def load_inputs(config: dict, engine):
    locked = {
        ENGINE: ENGINE_SHA256,
        CROSS_PREDICTIONS: CROSS_PREDICTIONS_SHA256,
        config["source_model"]: config["source_model_sha256"],
        config["target_frozen"]: config["target_frozen_sha256"],
        config["target_native_background"]: config["target_native_background_sha256"],
        config["target_native_val_position"]: config["target_native_val_position_sha256"],
        config["target_native_test_position"]: config["target_native_test_position_sha256"],
    }
    for path, expected_hash in locked.items():
        validate_regular(path, expected_hash)

    frozen = pd.read_csv(config["target_frozen"], sep="\t", low_memory=False)
    if len(frozen) != config["expected_rows"]:
        raise RuntimeError(f"Unexpected target rows: {len(frozen)}")
    if frozen["window_id"].astype(str).duplicated().any():
        raise RuntimeError("Target window_id is not unique")
    if frozen["split"].astype(str).value_counts().to_dict() != config["expected_splits"]:
        raise RuntimeError("Target split counts changed")
    if not frozen["sequence"].astype(str).str.len().eq(SEQUENCE_LENGTH).all():
        raise RuntimeError("Target sequence length changed")
    alphabet = set("".join(frozen["sequence"].astype(str).tolist()))
    if not alphabet.issubset(set("ACGT")):
        raise RuntimeError(f"Unexpected target alphabet: {sorted(alphabet)}")
    observed_positive = {
        split_name: int(
            ((frozen["split"].astype(str) == split_name)
             & (frozen["y_binary"].astype(int) == 1)).sum()
        )
        for split_name in ("val", "test")
    }
    if observed_positive != config["expected_positive"]:
        raise RuntimeError(f"Target positive counts changed: {observed_positive}")
    frozen.insert(0, "frozen_row_index", np.arange(len(frozen), dtype=np.int64))

    checkpoint = torch.load(config["source_model"], map_location="cpu", weights_only=False)
    model = engine.SimpleCNN201()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    saved = pd.read_csv(CROSS_PREDICTIONS, sep="\t", low_memory=False)
    saved = saved.loc[
        saved["direction"].astype(str).eq(config["direction"])
        & saved["model"].astype(str).eq("CNN")
        & saved["seed"].astype(str).eq("42")
    ].copy()
    if len(saved) != config["expected_splits"]["test"]:
        raise RuntimeError(f"Unexpected saved cross-prediction rows: {len(saved)}")
    if saved["window_id"].astype(str).duplicated().any():
        raise RuntimeError("Saved cross-prediction IDs are not unique")
    target_test = frozen.loc[frozen["split"].astype(str).eq("test")]
    if set(saved["window_id"].astype(str)) != set(target_test["window_id"].astype(str)):
        raise RuntimeError("Saved cross-prediction test IDs differ from target frozen test IDs")

    native_positions = {
        "val": pd.read_csv(config["target_native_val_position"], sep="\t"),
        "test": pd.read_csv(config["target_native_test_position"], sep="\t"),
    }
    for split_name, frame in native_positions.items():
        if frame["relative_position"].astype(int).tolist() != RELATIVE_POSITIONS.tolist():
            raise RuntimeError(f"Native {split_name} relative positions changed")
    return frozen, checkpoint, model, saved, native_positions


def load_exact_target_background(config: dict, frozen: pd.DataFrame) -> pd.DataFrame:
    saved = pd.read_csv(config["target_native_background"], sep="\t", low_memory=False)
    if len(saved) != BACKGROUND_SIZE or saved["window_id"].astype(str).duplicated().any():
        raise RuntimeError("Native target background is not exactly 100 unique rows")
    lookup = frozen.set_index(frozen["window_id"].astype(str), drop=False)
    if not set(saved["window_id"].astype(str)).issubset(set(lookup.index.astype(str))):
        raise RuntimeError("Native target background IDs missing from frozen target")
    rows = lookup.loc[saved["window_id"].astype(str).tolist()].copy().reset_index(drop=True)
    if not rows["split"].astype(str).eq("train").all():
        raise RuntimeError("Target background includes nontrain rows")
    if not rows["y_binary"].astype(int).eq(0).all():
        raise RuntimeError("Target background includes nonnegative rows")
    if not rows["window_id"].astype(str).equals(saved["window_id"].astype(str)):
        raise RuntimeError("Target background order could not be reproduced")
    return rows


def validate_or_write_initial_manifest(
    path: Path,
    config: dict,
    background_rows: pd.DataFrame,
) -> None:
    payload = {
        "analysis": "bidirectional cross-species DeepSHAP on all target validation/test positives",
        "direction": config["direction"],
        "source_species": config["source_species"],
        "target_species": config["target_species"],
        "model_seed": MODEL_SEED,
        "analysis_seed": ANALYSIS_SEED,
        "background_rule": "exact target-native formal DeepSHAP background: 100 target train negatives",
        "background_window_ids": background_rows["window_id"].astype(str).tolist(),
        "batch_size": BATCH_SIZE,
        "test_used_for_model_selection": False,
        "input_sha256": {
            str(ENGINE): ENGINE_SHA256,
            str(CROSS_PREDICTIONS): CROSS_PREDICTIONS_SHA256,
            str(config["source_model"]): config["source_model_sha256"],
            str(config["target_frozen"]): config["target_frozen_sha256"],
            str(config["target_native_background"]): config["target_native_background_sha256"],
            str(config["target_native_val_position"]): config["target_native_val_position_sha256"],
            str(config["target_native_test_position"]): config["target_native_test_position_sha256"],
        },
    }
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise RuntimeError("Existing initial manifest differs; refusing unsafe resume")
    else:
        atomic_json(payload, path)


def validate_chunk(path: Path, expected_ids: np.ndarray, expected_indices: np.ndarray) -> None:
    with np.load(path, allow_pickle=False) as saved:
        required = {
            "one_hot", "feature_shap_values", "additive_position_contributions",
            "observed_base_contributions", "frozen_row_indices", "window_ids",
            "cnn_pause_probability", "pause_logit_difference", "shap_sum_all_channels",
            "additivity_residual", "expected_value", "warning_count",
            "warning_categories", "warning_messages", "warning_multiplicities",
        }
        if required - set(saved.files):
            raise RuntimeError(f"Existing chunk is incomplete: {path}")
        n_rows = len(expected_ids)
        if saved["one_hot"].shape != (n_rows, 4, SEQUENCE_LENGTH):
            raise RuntimeError(f"Existing one-hot shape mismatch: {path}")
        if saved["feature_shap_values"].shape != (n_rows, 4, SEQUENCE_LENGTH):
            raise RuntimeError(f"Existing SHAP shape mismatch: {path}")
        if not np.array_equal(saved["window_ids"].astype(str), expected_ids.astype(str)):
            raise RuntimeError(f"Existing chunk window IDs differ: {path}")
        if not np.array_equal(saved["frozen_row_indices"].astype(int), expected_indices.astype(int)):
            raise RuntimeError(f"Existing chunk row indices differ: {path}")
        if not np.isfinite(saved["feature_shap_values"]).all():
            raise RuntimeError(f"Nonfinite SHAP values in existing chunk: {path}")


def compute_chunk(
    path: Path,
    rows: pd.DataFrame,
    model: nn.Module,
    wrapped_model: nn.Module,
    explainer,
    expected_value: float,
    engine,
) -> None:
    one_hot_np = engine.encode_sequences(rows["sequence"].astype(str).tolist())
    one_hot = torch.from_numpy(one_hot_np)
    with torch.no_grad():
        logits = wrapped_model(one_hot).numpy().reshape(-1)
        probabilities = torch.softmax(model(one_hot), dim=1)[:, 1].numpy()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        output = explainer.shap_values(one_hot, check_additivity=False)
    shap_values = normalize_shap_values(output, len(rows))
    if not np.isfinite(shap_values).all():
        raise RuntimeError(f"Nonfinite DeepSHAP output: {path}")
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
) -> tuple[dict, pd.DataFrame, dict]:
    array_keys = [
        "one_hot", "feature_shap_values", "additive_position_contributions",
        "observed_base_contributions", "frozen_row_indices", "window_ids",
        "cnn_pause_probability", "pause_logit_difference", "shap_sum_all_channels",
        "additivity_residual",
    ]
    collected = {key: [] for key in array_keys}
    warning_counts = Counter()
    expected_values = []
    for path in chunk_paths:
        with np.load(path, allow_pickle=False) as saved:
            for key in array_keys:
                collected[key].append(saved[key])
            expected_values.append(float(saved["expected_value"][0]))
            for category, message, count in zip(
                saved["warning_categories"].astype(str),
                saved["warning_messages"].astype(str),
                saved["warning_multiplicities"].astype(int),
            ):
                warning_counts[(category, message)] += int(count)
    combined = {key: np.concatenate(values, axis=0) for key, values in collected.items()}
    if len(combined["window_ids"]) != len(rows):
        raise RuntimeError(f"Combined row count mismatch for {split_name}")
    if not np.array_equal(combined["window_ids"].astype(str), rows["window_id"].astype(str)):
        raise RuntimeError(f"Combined window order mismatch for {split_name}")
    if max(expected_values) - min(expected_values) > 1e-7:
        raise RuntimeError(f"Expected value changed across {split_name} chunks")
    expected_value = expected_values[0]
    atomic_npz(
        workdir / f"cross_deepshap_{split_name}_positive_arrays.npz",
        **combined,
        relative_positions=RELATIVE_POSITIONS,
        expected_value=np.asarray([expected_value], dtype=np.float32),
    )

    sample_columns = [
        column for column in (
            "frozen_row_index", "window_id", "split", "y_binary", "chrom", "start",
            "end", "strand", "center_1based", "genomic_block_id", "event_id",
            "matched_positive_id"
        ) if column in rows.columns
    ]
    sample_frame = rows[sample_columns].reset_index(drop=True).copy()
    sample_frame["cnn_pause_probability"] = combined["cnn_pause_probability"]
    sample_frame["pause_logit_difference"] = combined["pause_logit_difference"]
    sample_frame["shap_sum_all_channels"] = combined["shap_sum_all_channels"]
    sample_frame["expected_value"] = expected_value
    sample_frame["additivity_residual"] = combined["additivity_residual"]
    atomic_tsv(sample_frame, workdir / f"cross_deepshap_{split_name}_positive_sample_qc.tsv")

    additive = combined["additive_position_contributions"]
    observed = combined["observed_base_contributions"]
    position = pd.DataFrame(
        {
            "relative_position": RELATIVE_POSITIONS,
            "mean_additive_contribution": additive.mean(axis=0),
            "mean_abs_additive_contribution": np.abs(additive).mean(axis=0),
            "additive_positive_fraction": (additive > 0).mean(axis=0),
            "mean_observed_base_contribution": observed.mean(axis=0),
            "mean_abs_observed_base_contribution": np.abs(observed).mean(axis=0),
            "observed_base_positive_fraction": (observed > 0).mean(axis=0),
        }
    )
    atomic_tsv(position, workdir / f"cross_deepshap_{split_name}_positive_position_summary.tsv")
    warning_frame = pd.DataFrame(
        [
            {
                "split": split_name,
                "warning_category": key[0],
                "warning_message": key[1],
                "count": count,
            }
            for key, count in sorted(warning_counts.items())
        ],
        columns=["split", "warning_category", "warning_message", "count"],
    )
    atomic_tsv(warning_frame, workdir / f"cross_deepshap_{split_name}_warning_summary.tsv")
    residual = combined["additivity_residual"].astype(float)
    qc = {
        "split": split_name,
        "n_positive": int(len(rows)),
        "n_chunks": int(len(chunk_paths)),
        "expected_value": float(expected_value),
        "mean_abs_additivity_residual": float(np.mean(np.abs(residual))),
        "max_abs_additivity_residual": float(np.max(np.abs(residual))),
        "mean_cnn_pause_probability": float(np.mean(combined["cnn_pause_probability"])),
        "median_cnn_pause_probability": float(np.median(combined["cnn_pause_probability"])),
        "warning_count": int(sum(warning_counts.values())),
    }
    qc["status"] = (
        "pass"
        if qc["mean_abs_additivity_residual"] <= 1e-3
        and qc["max_abs_additivity_residual"] <= 1e-2
        else "review"
    )
    atomic_json(qc, workdir / f"cross_deepshap_{split_name}_qc.json")
    return combined, position, qc


def compare_to_native(
    config: dict,
    split_outputs: dict,
    native_positions: dict,
    workdir: Path,
) -> pd.DataFrame:
    position_frames = []
    metric_rows = []
    for split_name in ("val", "test"):
        cross = split_outputs[split_name][1]
        native = native_positions[split_name]
        frame = pd.DataFrame(
            {
                "direction": config["direction"],
                "source_species": config["source_species"],
                "target_species": config["target_species"],
                "split": split_name,
                "relative_position": RELATIVE_POSITIONS,
                "cross_mean_additive_contribution": cross["mean_additive_contribution"],
                "native_mean_additive_contribution": native["mean_additive_contribution"],
                "cross_mean_abs_additive_contribution": cross["mean_abs_additive_contribution"],
                "native_mean_abs_additive_contribution": native["mean_abs_additive_contribution"],
            }
        )
        position_frames.append(frame)
        cross_signed = frame["cross_mean_additive_contribution"].to_numpy(dtype=float)
        native_signed = frame["native_mean_additive_contribution"].to_numpy(dtype=float)
        cross_abs = frame["cross_mean_abs_additive_contribution"].to_numpy(dtype=float)
        native_abs = frame["native_mean_abs_additive_contribution"].to_numpy(dtype=float)
        metric_rows.append(
            {
                "direction": config["direction"],
                "source_species": config["source_species"],
                "target_species": config["target_species"],
                "split": split_name,
                "signed_position_pearson_cross_vs_native": pearson(cross_signed, native_signed),
                "absolute_position_pearson_cross_vs_native": pearson(cross_abs, native_abs),
                "top20_absolute_position_overlap_count": top_position_overlap(cross_abs, native_abs),
                "top20_absolute_position_overlap_fraction": top_position_overlap(cross_abs, native_abs) / 20.0,
                "cross_abs_center10_fraction": center_fraction(cross_abs, 10),
                "native_abs_center10_fraction": center_fraction(native_abs, 10),
                "cross_abs_center20_fraction": center_fraction(cross_abs, 20),
                "native_abs_center20_fraction": center_fraction(native_abs, 20),
                "cross_to_native_total_abs_scale_ratio": float(cross_abs.sum() / native_abs.sum()),
            }
        )
    atomic_tsv(
        pd.concat(position_frames, ignore_index=True),
        workdir / "cross_vs_native_position_comparison.tsv",
    )
    metrics_frame = pd.DataFrame(metric_rows)
    atomic_tsv(metrics_frame, workdir / "cross_vs_native_profile_metrics.tsv")
    return metrics_frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", required=True, type=int)
    args = parser.parse_args()
    if not 0 <= args.task_id < len(CONFIGS):
        raise ValueError("task-id must be 0 or 1")
    config = CONFIGS[args.task_id]
    final_outdir = OUTROOT / config["direction"]
    workdir = OUTROOT / f"{config['direction']}.work"
    if final_outdir.exists():
        raise FileExistsError(f"Refusing to overwrite: {final_outdir}")
    OUTROOT.mkdir(parents=True, exist_ok=True)
    if OUTROOT.is_symlink() or (workdir.exists() and workdir.is_symlink()):
        raise RuntimeError("Refusing symlink output or work directory")
    workdir.mkdir(mode=0o750, exist_ok=True)
    chunk_dir = workdir / "chunks"
    chunk_dir.mkdir(mode=0o750, exist_ok=True)

    engine = load_engine()
    engine.set_seed(ANALYSIS_SEED)
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))))
    frozen, checkpoint, model, saved_cross, native_positions = load_inputs(config, engine)
    background_rows = load_exact_target_background(config, frozen)
    validate_or_write_initial_manifest(workdir / "run_manifest_initial.json", config, background_rows)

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
        raise RuntimeError("DeepSHAP expected value differs from target background mean logit")
    background_output = background_rows[
        [
            column for column in (
                "frozen_row_index", "window_id", "split", "y_binary", "chrom", "start",
                "end", "strand", "center_1based", "genomic_block_id"
            ) if column in background_rows.columns
        ]
    ].copy()
    background_output.insert(0, "direction", config["direction"])
    background_output.insert(1, "formal_role", "exact_target_native_background_train_negative")
    atomic_tsv(background_output, workdir / "cross_deepshap_background_selection.tsv")

    print(
        f"CROSS_DEEPSHAP_START\t{config['direction']}\t"
        f"source_model_epoch={checkpoint.get('epoch')}\ttarget={config['target_species']}",
        flush=True,
    )
    split_outputs = {}
    for split_name in ("val", "test"):
        rows = frozen.loc[
            frozen["split"].astype(str).eq(split_name)
            & frozen["y_binary"].astype(int).eq(1)
        ].copy()
        if len(rows) != config["expected_positive"][split_name]:
            raise RuntimeError(f"Unexpected target {split_name} positive count")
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
                    chunk_path,
                    chunk_rows,
                    model,
                    wrapped_model,
                    explainer,
                    expected_value,
                    engine,
                )
                action = "computed"
            chunk_paths.append(chunk_path)
            print(
                f"chunk\t{split_name}\t{chunk_index + 1}/{n_chunks}\t"
                f"rows={start}:{end}\t{action}",
                flush=True,
            )
        split_outputs[split_name] = combine_chunks(split_name, rows, chunk_paths, workdir)
        print(
            f"split_done\t{split_name}\tstatus={split_outputs[split_name][2]['status']}",
            flush=True,
        )

    test_rows = frozen.loc[frozen["split"].astype(str).eq("test")].copy()
    one_hot_test = torch.from_numpy(
        engine.encode_sequences(test_rows["sequence"].astype(str).tolist())
    )
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(test_rows), 512):
            probabilities.append(
                torch.softmax(model(one_hot_test[start:start + 512]), dim=1)[:, 1].numpy()
            )
    probability = np.concatenate(probabilities)
    reconstructed = pd.Series(
        probability,
        index=test_rows["window_id"].astype(str),
    )
    saved_lookup = saved_cross.set_index(saved_cross["window_id"].astype(str))["score"]
    prediction_max_abs_error = float(
        np.max(np.abs(reconstructed.loc[saved_lookup.index].to_numpy() - saved_lookup.to_numpy(dtype=float)))
    )
    if prediction_max_abs_error > 1e-6:
        raise RuntimeError(
            f"Source model does not reproduce formal cross-species test predictions: {prediction_max_abs_error}"
        )

    val_cross = split_outputs["val"][1]
    test_cross = split_outputs["test"][1]
    val_signed = val_cross["mean_additive_contribution"].to_numpy(dtype=float)
    test_signed = test_cross["mean_additive_contribution"].to_numpy(dtype=float)
    val_abs = val_cross["mean_abs_additive_contribution"].to_numpy(dtype=float)
    test_abs = test_cross["mean_abs_additive_contribution"].to_numpy(dtype=float)
    cross_val_test = pd.DataFrame(
        {
            "relative_position": RELATIVE_POSITIONS,
            "val_mean_additive_contribution": val_signed,
            "test_mean_additive_contribution": test_signed,
            "val_mean_abs_additive_contribution": val_abs,
            "test_mean_abs_additive_contribution": test_abs,
        }
    )
    atomic_tsv(cross_val_test, workdir / "cross_deepshap_val_test_position_comparison.tsv")
    cross_vs_native_metrics = compare_to_native(
        config, split_outputs, native_positions, workdir
    )

    qc = {
        "status": (
            "pass"
            if split_outputs["val"][2]["status"] == "pass"
            and split_outputs["test"][2]["status"] == "pass"
            else "review"
        ),
        "direction": config["direction"],
        "source_species": config["source_species"],
        "target_species": config["target_species"],
        "model_seed": MODEL_SEED,
        "analysis_seed": ANALYSIS_SEED,
        "background_source": "exact target-native formal DeepSHAP background",
        "n_background": BACKGROUND_SIZE,
        "background_mean_pause_probability": float(background_probabilities.mean()),
        "background_mean_logit_difference": float(background_logits.mean()),
        "expected_value": expected_value,
        "expected_value_error": expected_value_error,
        "formal_cross_test_prediction_max_abs_error": prediction_max_abs_error,
        "validation": split_outputs["val"][2],
        "test": split_outputs["test"][2],
        "signed_position_profile_pearson_val_vs_test": pearson(val_signed, test_signed),
        "absolute_position_profile_pearson_val_vs_test": pearson(val_abs, test_abs),
        "top20_absolute_position_overlap_val_vs_test": top_position_overlap(val_abs, test_abs),
        "cross_vs_native_profile_metrics": cross_vs_native_metrics.to_dict(orient="records"),
        "test_used_for_training_or_model_selection": False,
        "python": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "shap_version": shap.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    atomic_json(qc, workdir / "cross_deepshap_qc_summary.json")
    main_outputs = [
        workdir / "cross_deepshap_background_selection.tsv",
        workdir / "cross_deepshap_val_positive_arrays.npz",
        workdir / "cross_deepshap_test_positive_arrays.npz",
        workdir / "cross_deepshap_val_positive_position_summary.tsv",
        workdir / "cross_deepshap_test_positive_position_summary.tsv",
        workdir / "cross_deepshap_val_test_position_comparison.tsv",
        workdir / "cross_vs_native_position_comparison.tsv",
        workdir / "cross_vs_native_profile_metrics.tsv",
        workdir / "cross_deepshap_qc_summary.json",
    ]
    for output in main_outputs:
        if not output.is_file():
            raise RuntimeError(f"Missing final output: {output}")
    manifest = {
        "status": qc["status"],
        "direction": config["direction"],
        "source_species": config["source_species"],
        "target_species": config["target_species"],
        "model_seed": MODEL_SEED,
        "analysis_seed": ANALYSIS_SEED,
        "n_background": BACKGROUND_SIZE,
        "validation_positive": config["expected_positive"]["val"],
        "test_positive": config["expected_positive"]["test"],
        "chunk_count": len(list(chunk_dir.glob("*.npz"))),
        "input_sha256": json.loads(
            (workdir / "run_manifest_initial.json").read_text()
        )["input_sha256"],
        "output_sha256": {output.name: sha256(output) for output in main_outputs},
    }
    atomic_json(manifest, workdir / "cross_deepshap_manifest.json")
    (workdir / "CROSS_DEEPSHAP_COMPLETE").write_text("PASS\n")
    if qc["status"] != "pass":
        raise RuntimeError("Cross-species DeepSHAP QC requires review; refusing finalization")
    os.replace(workdir, final_outdir)
    print("CROSS_DEEPSHAP_DONE", flush=True)
    print(f"direction\t{config['direction']}", flush=True)
    print(f"val_n\t{config['expected_positive']['val']}", flush=True)
    print(f"test_n\t{config['expected_positive']['test']}", flush=True)
    print(f"prediction_max_abs_error\t{prediction_max_abs_error:.10g}", flush=True)
    print(f"val_test_abs_position_pearson\t{pearson(val_abs, test_abs):.8f}", flush=True)
    print(f"output_dir\t{final_outdir}", flush=True)


if __name__ == "__main__":
    main()
