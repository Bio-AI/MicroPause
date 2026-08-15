#!/usr/bin/env python3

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

import codex_deepshap_pilot_cnn201_seed42_v1 as pilot


MODEL_DIR = pilot.MODEL_DIR
PILOT_DIR = MODEL_DIR / "deepshap_pilot_v1"
PILOT_SELECTION = PILOT_DIR / "pilot_sequence_selection.tsv"
OUTDIR = MODEL_DIR / "deepshap_formal_val_test_v1"
CHUNK_DIR = OUTDIR / "chunks"
COMPLETE_FLAG = OUTDIR / "FORMAL_DEEPSHAP_COMPLETE"

MODEL_SEED = 42
ANALYSIS_SEED = 42
BATCH_SIZE = 100
EXPECTED_BACKGROUND = 100
EXPECTED_POSITIVE_COUNTS = {"val": 5241, "test": 5190}
SEQUENCE_LENGTH = 201
RELATIVE_POSITIONS = np.arange(-100, 101, dtype=np.int16)


def atomic_write_npz(path, **arrays):
    temp = path.with_suffix(path.suffix + ".tmp")
    with open(temp, "wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temp, path)


def warning_counter(caught):
    return Counter(
        (item.category.__name__, str(item.message)) for item in caught
    )


def pearson(left, right):
    left = np.asarray(left, dtype=float).reshape(-1)
    right = np.asarray(right, dtype=float).reshape(-1)
    if left.size != right.size:
        raise RuntimeError("Correlation arrays have different sizes")
    if np.std(left) == 0 or np.std(right) == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def validate_existing_chunk(path, expected_ids, expected_rows):
    with np.load(path, allow_pickle=False) as saved:
        required = {
            "one_hot",
            "feature_shap_values",
            "additive_position_contributions",
            "observed_base_contributions",
            "frozen_row_indices",
            "window_ids",
            "cnn_pause_probability",
            "pause_logit_difference",
            "shap_sum_all_channels",
            "additivity_residual",
            "expected_value",
            "prediction_max_abs_error",
            "warning_count",
            "warning_categories",
            "warning_messages",
            "warning_multiplicities",
        }
        missing = required - set(saved.files)
        if missing:
            raise RuntimeError(f"Existing chunk {path} lacks keys: {sorted(missing)}")
        if saved["feature_shap_values"].shape != (
            expected_rows,
            4,
            SEQUENCE_LENGTH,
        ):
            raise RuntimeError(f"Existing chunk {path} has an unexpected SHAP shape")
        if saved["one_hot"].shape != (expected_rows, 4, SEQUENCE_LENGTH):
            raise RuntimeError(f"Existing chunk {path} has an unexpected one-hot shape")
        if not np.array_equal(saved["window_ids"].astype(str), expected_ids):
            raise RuntimeError(f"Existing chunk {path} has different window IDs")
        if not np.isfinite(saved["feature_shap_values"]).all():
            raise RuntimeError(f"Existing chunk {path} contains non-finite SHAP values")


def compute_chunk(
    path,
    rows,
    frozen_indices,
    model,
    wrapped_model,
    explainer,
    expected_value,
    prediction_lookup,
):
    sequences = rows["sequence"].astype(str).tolist()
    one_hot_np = pilot.one_hot_encode(sequences)
    one_hot = torch.from_numpy(one_hot_np)

    with torch.no_grad():
        logits = wrapped_model(one_hot).numpy().reshape(-1)
        probabilities = torch.softmax(model(one_hot), dim=1)[:, 1].numpy()

    saved_scores = prediction_lookup.loc[rows["window_id"].tolist()].to_numpy(
        dtype=float
    )
    prediction_max_abs_error = float(
        np.max(np.abs(saved_scores - probabilities))
    )
    if prediction_max_abs_error > 1e-6:
        raise RuntimeError(
            f"Prediction reconstruction failed for {path}: "
            f"max_abs_error={prediction_max_abs_error}"
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        output = explainer.shap_values(one_hot, check_additivity=False)
    shap_values = pilot.normalize_shap_values(output, len(rows))
    if not np.isfinite(shap_values).all():
        raise RuntimeError(f"DeepSHAP output contains non-finite values for {path}")

    additive_position = shap_values.sum(axis=1)
    observed_base = (shap_values * one_hot_np).sum(axis=1)
    shap_sum = additive_position.sum(axis=1)
    residual = logits - expected_value - shap_sum

    counts = warning_counter(caught)
    categories = np.asarray([key[0] for key in counts], dtype=str)
    messages = np.asarray([key[1] for key in counts], dtype=str)
    multiplicities = np.asarray(list(counts.values()), dtype=np.int32)

    atomic_write_npz(
        path,
        one_hot=one_hot_np,
        feature_shap_values=shap_values,
        additive_position_contributions=additive_position.astype(np.float32),
        observed_base_contributions=observed_base.astype(np.float32),
        frozen_row_indices=np.asarray(frozen_indices, dtype=np.int64),
        window_ids=rows["window_id"].to_numpy(dtype=str),
        cnn_pause_probability=probabilities.astype(np.float32),
        pause_logit_difference=logits.astype(np.float32),
        shap_sum_all_channels=shap_sum.astype(np.float32),
        additivity_residual=residual.astype(np.float32),
        expected_value=np.asarray([expected_value], dtype=np.float32),
        prediction_max_abs_error=np.asarray(
            [prediction_max_abs_error], dtype=np.float64
        ),
        warning_count=np.asarray([len(caught)], dtype=np.int32),
        warning_categories=categories,
        warning_messages=messages,
        warning_multiplicities=multiplicities,
    )


def load_and_combine_chunks(split_name, rows, frozen_indices, chunk_paths):
    array_keys = [
        "one_hot",
        "feature_shap_values",
        "additive_position_contributions",
        "observed_base_contributions",
        "frozen_row_indices",
        "window_ids",
        "cnn_pause_probability",
        "pause_logit_difference",
        "shap_sum_all_channels",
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
            categories = saved["warning_categories"].astype(str)
            messages = saved["warning_messages"].astype(str)
            multiplicities = saved["warning_multiplicities"].astype(int)
            for category, message, count in zip(
                categories, messages, multiplicities
            ):
                warning_counts[(category, message)] += int(count)

    combined = {key: np.concatenate(values, axis=0) for key, values in collected.items()}
    expected_ids = rows["window_id"].to_numpy(dtype=str)
    if not np.array_equal(combined["window_ids"].astype(str), expected_ids):
        raise RuntimeError(f"Combined {split_name} window order is incorrect")
    if not np.array_equal(
        combined["frozen_row_indices"], np.asarray(frozen_indices, dtype=np.int64)
    ):
        raise RuntimeError(f"Combined {split_name} frozen indices are incorrect")
    if len(combined["window_ids"]) != EXPECTED_POSITIVE_COUNTS[split_name]:
        raise RuntimeError(f"Combined {split_name} row count is incorrect")
    if max(expected_values) - min(expected_values) > 1e-7:
        raise RuntimeError(f"Expected value changed across {split_name} chunks")

    final_npz = OUTDIR / f"deepshap_{split_name}_positive_arrays.npz"
    atomic_write_npz(
        final_npz,
        **combined,
        relative_positions=RELATIVE_POSITIONS,
        expected_value=np.asarray([expected_values[0]], dtype=np.float32),
    )

    sample_frame = rows[
        [
            "original_row_index",
            "window_id",
            "split",
            "y_binary",
            "chrom",
            "start",
            "end",
            "strand",
            "center_1based",
            "event_id",
        ]
    ].reset_index(drop=True)
    sample_frame["frozen_row_index"] = combined["frozen_row_indices"]
    sample_frame["cnn_pause_probability"] = combined["cnn_pause_probability"]
    sample_frame["pause_logit_difference"] = combined["pause_logit_difference"]
    sample_frame["shap_sum_all_channels"] = combined["shap_sum_all_channels"]
    sample_frame["expected_value"] = expected_values[0]
    sample_frame["additivity_residual"] = combined["additivity_residual"]
    pilot.atomic_write_dataframe(
        sample_frame,
        OUTDIR / f"deepshap_{split_name}_positive_sample_qc.tsv",
    )

    additive_position = combined["additive_position_contributions"]
    observed_base = combined["observed_base_contributions"]
    position_frame = pd.DataFrame(
        {
            "relative_position": RELATIVE_POSITIONS,
            "mean_additive_contribution": additive_position.mean(axis=0),
            "mean_abs_additive_contribution": np.abs(additive_position).mean(axis=0),
            "additive_positive_fraction": (additive_position > 0).mean(axis=0),
            "mean_observed_base_contribution": observed_base.mean(axis=0),
            "mean_abs_observed_base_contribution": np.abs(observed_base).mean(axis=0),
            "observed_base_positive_fraction": (observed_base > 0).mean(axis=0),
        }
    )
    pilot.atomic_write_dataframe(
        position_frame,
        OUTDIR / f"deepshap_{split_name}_positive_position_summary.tsv",
    )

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
    pilot.atomic_write_dataframe(
        warning_frame,
        OUTDIR / f"deepshap_{split_name}_warning_summary.tsv",
    )

    residual = combined["additivity_residual"].astype(float)
    qc = {
        "split": split_name,
        "n_positive": int(len(rows)),
        "n_chunks": int(len(chunk_paths)),
        "prediction_max_abs_error": float(max(prediction_errors)),
        "expected_value": float(expected_values[0]),
        "mean_abs_additivity_residual": float(np.mean(np.abs(residual))),
        "max_abs_additivity_residual": float(np.max(np.abs(residual))),
        "mean_cnn_pause_probability": float(
            np.mean(combined["cnn_pause_probability"])
        ),
        "median_cnn_pause_probability": float(
            np.median(combined["cnn_pause_probability"])
        ),
        "warning_count": int(sum(warning_counts.values())),
        "arrays_file": str(final_npz),
    }
    qc["status"] = (
        "pass"
        if qc["prediction_max_abs_error"] <= 1e-6
        and qc["mean_abs_additivity_residual"] <= 1e-3
        and qc["max_abs_additivity_residual"] <= 1e-2
        else "review"
    )
    pilot.atomic_write_json(qc, OUTDIR / f"deepshap_{split_name}_qc.json")
    return combined, position_frame, qc


def save_comparison_plot(val_position, test_position):
    positions = val_position["relative_position"].to_numpy()
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True)

    axes[0].plot(
        positions,
        val_position["mean_additive_contribution"],
        color="#007f73",
        linewidth=1.5,
        label="Validation positives",
    )
    axes[0].plot(
        positions,
        test_position["mean_additive_contribution"],
        color="#c55b5b",
        linewidth=1.3,
        label="Test positives",
    )
    axes[0].axhline(0, color="#888888", linewidth=0.8)
    axes[0].axvline(0, color="#444444", linewidth=0.9, linestyle="--")
    axes[0].set_ylabel("Mean additive contribution")
    axes[0].legend(frameon=False)

    axes[1].plot(
        positions,
        val_position["mean_abs_additive_contribution"],
        color="#365c75",
        linewidth=1.5,
        label="Validation positives",
    )
    axes[1].plot(
        positions,
        test_position["mean_abs_additive_contribution"],
        color="#d17b36",
        linewidth=1.3,
        label="Test positives",
    )
    axes[1].axvline(0, color="#444444", linewidth=0.9, linestyle="--")
    axes[1].set_ylabel("Mean absolute contribution")
    axes[1].set_xlabel("Position relative to shared summit (bp)")
    axes[1].legend(frameon=False)
    fig.suptitle("Formal DeepSHAP: Validation and Test positive sequences")
    fig.tight_layout()
    fig.savefig(OUTDIR / "deepshap_formal_val_test_position_comparison.png", dpi=220)
    fig.savefig(OUTDIR / "deepshap_formal_val_test_position_comparison.pdf")
    plt.close(fig)


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    if COMPLETE_FLAG.exists():
        print(f"FORMAL_DEEPSHAP_ALREADY_COMPLETE\t{OUTDIR}", flush=True)
        return

    pilot.set_seed(ANALYSIS_SEED)
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))))

    required = (
        pilot.FROZEN_TSV,
        pilot.MODEL_PATH,
        pilot.PREDICTIONS_TSV,
        PILOT_SELECTION,
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    frozen = pd.read_csv(pilot.FROZEN_TSV, sep="\t", low_memory=False)
    predictions = pd.read_csv(pilot.PREDICTIONS_TSV, sep="\t", low_memory=False)
    selection = pd.read_csv(PILOT_SELECTION, sep="\t")
    if len(frozen) != pilot.EXPECTED_FROZEN_ROWS:
        raise RuntimeError(f"Frozen row count changed: {len(frozen)}")
    if frozen["split"].value_counts().to_dict() != pilot.EXPECTED_SPLIT_COUNTS:
        raise RuntimeError("Frozen split counts changed")
    if not frozen["window_id"].is_unique:
        raise RuntimeError("Frozen window IDs are not unique")
    if len(predictions) != pilot.EXPECTED_FROZEN_ROWS:
        raise RuntimeError("Saved predictions do not cover the frozen dataset")
    if not predictions["window_id"].is_unique:
        raise RuntimeError("Saved prediction window IDs are not unique")

    frozen_by_id = frozen.set_index("window_id", drop=False)
    background_ids = selection.loc[
        selection["pilot_role"] == "background_train_negative", "window_id"
    ].tolist()
    if len(background_ids) != EXPECTED_BACKGROUND:
        raise RuntimeError(f"Unexpected background count: {len(background_ids)}")
    background_rows = frozen_by_id.loc[background_ids].copy()
    if set(background_rows["split"]) != {"train"} or set(
        background_rows["y_binary"].astype(int)
    ) != {0}:
        raise RuntimeError("Formal background is not the pilot train-negative set")

    background_np = pilot.one_hot_encode(
        background_rows["sequence"].astype(str).tolist()
    )
    background = torch.from_numpy(background_np)

    checkpoint = torch.load(pilot.MODEL_PATH, map_location="cpu", weights_only=False)
    model = pilot.SimpleCNN201()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    wrapped_model = pilot.PauseLogitDifference(model)
    wrapped_model.eval()
    with torch.no_grad():
        background_logits = wrapped_model(background).numpy().reshape(-1)
        background_probabilities = torch.softmax(model(background), dim=1)[
            :, 1
        ].numpy()

    explainer = shap.DeepExplainer(wrapped_model, background)
    expected_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    direct_background_mean = float(background_logits.mean())
    expected_value_error = abs(expected_value - direct_background_mean)
    if expected_value_error > 1e-5:
        raise RuntimeError("DeepSHAP expected value differs from background mean logit")

    prediction_lookup = predictions.set_index("window_id")["cnn_score"]
    background_saved_scores = prediction_lookup.loc[background_ids].to_numpy(dtype=float)
    background_prediction_error = float(
        np.max(np.abs(background_saved_scores - background_probabilities))
    )
    if background_prediction_error > 1e-6:
        raise RuntimeError("Reconstructed background predictions differ from saved scores")

    background_output = background_rows[
        [
            "original_row_index",
            "window_id",
            "split",
            "y_binary",
            "chrom",
            "start",
            "end",
            "strand",
            "center_1based",
        ]
    ].reset_index(drop=True)
    background_output.insert(0, "formal_role", "background_train_negative")
    pilot.atomic_write_dataframe(
        background_output,
        OUTDIR / "deepshap_formal_background_selection.tsv",
    )

    print("FORMAL_DEEPSHAP_START", flush=True)
    print(f"model\t{pilot.MODEL_PATH}", flush=True)
    print(f"best_epoch\t{checkpoint['epoch']}", flush=True)
    print(f"background\texact pilot matched negatives n={len(background_rows)}", flush=True)
    print(f"expected_value\t{expected_value:.10g}", flush=True)
    print(f"batch_size\t{BATCH_SIZE}", flush=True)

    split_outputs = {}
    for split_name in ("val", "test"):
        candidate_indices = frozen.index[
            (frozen["split"] == split_name) & (frozen["y_binary"].astype(int) == 1)
        ].to_numpy(dtype=int)
        if len(candidate_indices) != EXPECTED_POSITIVE_COUNTS[split_name]:
            raise RuntimeError(
                f"Unexpected {split_name} positive count: {len(candidate_indices)}"
            )
        rows = frozen.loc[candidate_indices].copy()
        chunk_paths = []
        n_chunks = (len(rows) + BATCH_SIZE - 1) // BATCH_SIZE
        print(
            f"split_start\t{split_name}\tn={len(rows)}\tchunks={n_chunks}",
            flush=True,
        )

        for chunk_index, start in enumerate(range(0, len(rows), BATCH_SIZE)):
            end = min(start + BATCH_SIZE, len(rows))
            chunk_rows = rows.iloc[start:end].copy()
            chunk_indices = candidate_indices[start:end]
            chunk_path = CHUNK_DIR / (
                f"{split_name}_positive_chunk_{chunk_index:04d}.npz"
            )
            expected_ids = chunk_rows["window_id"].to_numpy(dtype=str)
            if chunk_path.exists():
                validate_existing_chunk(chunk_path, expected_ids, len(chunk_rows))
                action = "resumed"
            else:
                compute_chunk(
                    chunk_path,
                    chunk_rows,
                    chunk_indices,
                    model,
                    wrapped_model,
                    explainer,
                    expected_value,
                    prediction_lookup,
                )
                action = "computed"
            chunk_paths.append(chunk_path)
            print(
                f"chunk\t{split_name}\t{chunk_index + 1}/{n_chunks}\t"
                f"rows={start}:{end}\t{action}",
                flush=True,
            )

        split_outputs[split_name] = load_and_combine_chunks(
            split_name,
            rows,
            candidate_indices,
            chunk_paths,
        )
        print(
            f"split_done\t{split_name}\tstatus={split_outputs[split_name][2]['status']}",
            flush=True,
        )

    val_combined, val_position, val_qc = split_outputs["val"]
    test_combined, test_position, test_qc = split_outputs["test"]
    save_comparison_plot(val_position, test_position)

    val_abs = val_position["mean_abs_additive_contribution"].to_numpy()
    test_abs = test_position["mean_abs_additive_contribution"].to_numpy()
    val_signed = val_position["mean_additive_contribution"].to_numpy()
    test_signed = test_position["mean_additive_contribution"].to_numpy()
    top20_val = set(np.argsort(val_abs)[-20:].tolist())
    top20_test = set(np.argsort(test_abs)[-20:].tolist())
    position_comparison = pd.DataFrame(
        {
            "relative_position": RELATIVE_POSITIONS,
            "val_mean_additive_contribution": val_signed,
            "test_mean_additive_contribution": test_signed,
            "val_mean_abs_additive_contribution": val_abs,
            "test_mean_abs_additive_contribution": test_abs,
            "val_top20": [index in top20_val for index in range(SEQUENCE_LENGTH)],
            "test_top20": [index in top20_test for index in range(SEQUENCE_LENGTH)],
        }
    )
    pilot.atomic_write_dataframe(
        position_comparison,
        OUTDIR / "deepshap_formal_val_test_position_comparison.tsv",
    )

    formal_qc = {
        "status": "pass"
        if val_qc["status"] == "pass" and test_qc["status"] == "pass"
        else "review",
        "model_seed": MODEL_SEED,
        "analysis_seed": ANALYSIS_SEED,
        "model_path": str(pilot.MODEL_PATH),
        "frozen_dataset": str(pilot.FROZEN_TSV),
        "background_source": "exact 100 train negatives used by DeepSHAP pilot",
        "n_background": int(len(background_rows)),
        "background_mean_pause_probability": float(
            np.mean(background_probabilities)
        ),
        "background_mean_logit_difference": direct_background_mean,
        "expected_value": expected_value,
        "expected_value_error": expected_value_error,
        "background_prediction_max_abs_error": background_prediction_error,
        "batch_size": BATCH_SIZE,
        "validation": val_qc,
        "test": test_qc,
        "signed_position_profile_pearson_val_vs_test": pearson(
            val_signed, test_signed
        ),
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
        "output_dir": str(OUTDIR),
    }
    pilot.atomic_write_json(formal_qc, OUTDIR / "deepshap_formal_qc_summary.json")
    COMPLETE_FLAG.write_text("complete\n", encoding="utf-8")

    print("FORMAL_DEEPSHAP_DONE", flush=True)
    print(f"status\t{formal_qc['status']}", flush=True)
    print(f"val_n\t{val_qc['n_positive']}", flush=True)
    print(f"test_n\t{test_qc['n_positive']}", flush=True)
    print(
        "val_test_abs_position_pearson\t"
        f"{formal_qc['absolute_position_profile_pearson_val_vs_test']:.8f}",
        flush=True,
    )
    print(
        f"top20_position_overlap\t{formal_qc['top20_position_overlap_count']}/20",
        flush=True,
    )
    print(f"output_dir\t{OUTDIR}", flush=True)


if __name__ == "__main__":
    main()
