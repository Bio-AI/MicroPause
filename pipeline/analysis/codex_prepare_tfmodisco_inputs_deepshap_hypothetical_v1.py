#!/usr/bin/env python3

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
from shap.explainers._deep.deep_pytorch import (
    PyTorchDeep,
    add_interim_values,
    deeplift_grad,
)

import codex_deepshap_pilot_cnn201_seed42_v1 as pilot


MODEL_DIR = pilot.MODEL_DIR
FORMAL_DIR = MODEL_DIR / "deepshap_formal_val_test_v1"
PILOT_SELECTION = MODEL_DIR / "deepshap_pilot_v1/pilot_sequence_selection.tsv"
OUTDIR = FORMAL_DIR / "tfmodisco_inputs_hypothetical_v1"
CHUNK_DIR = OUTDIR / "chunks"
COMPLETE_FLAG = OUTDIR / "TFMODISCO_INPUTS_COMPLETE"

MODEL_SEED = 42
PROJECTION_SEED = 42
INPUT_ORDER_SEED = 42
BATCH_SIZE = 100
PILOT_GATE_ROWS = 100
EXPECTED_BACKGROUND = 100
EXPECTED_COUNTS = {"val": 5241, "test": 5190}
SEQUENCE_LENGTH = 201

ROLE_NAMES = {
    "val": "validation_discovery",
    "test": "test_confirmation",
}


def atomic_write_npz(path, **arrays):
    temp = path.with_suffix(path.suffix + ".tmp")
    with open(temp, "wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temp, path)


def atomic_write_npy(path, array):
    temp = path.with_suffix(path.suffix + ".tmp")
    with open(temp, "wb") as handle:
        np.save(handle, array, allow_pickle=False)
    os.replace(temp, path)


def warning_counter(caught):
    return Counter(
        (item.category.__name__, str(item.message)) for item in caught
    )


def calculate_hypothetical_contribs(
    deep_explainer,
    inputs_np,
    background,
    background_np,
):
    n_examples = inputs_np.shape[0]
    n_background = background_np.shape[0]
    hypothetical = np.zeros_like(inputs_np, dtype=np.float32)
    warnings_seen = Counter()

    for row_index in range(n_examples):
        sample = torch.from_numpy(inputs_np[row_index : row_index + 1])
        tiled_sample = sample.repeat((n_background, 1, 1))
        joint_input = torch.cat((tiled_sample, background), dim=0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            multipliers_all = deep_explainer.gradient(0, [joint_input])[0]
        warnings_seen.update(warning_counter(caught))

        multipliers = multipliers_all[n_background:]
        if multipliers.shape != background_np.shape:
            raise RuntimeError(
                "Unexpected DeepSHAP multiplier shape: "
                f"{multipliers.shape}; expected {background_np.shape}"
            )
        reference_projection = np.sum(
            multipliers * background_np,
            axis=1,
            keepdims=True,
        )
        hypothetical[row_index] = np.mean(
            multipliers - reference_projection,
            axis=0,
        ).astype(np.float32)

    return hypothetical, warnings_seen


def validate_existing_chunk(path, expected_ids, expected_rows):
    with np.load(path, allow_pickle=False) as saved:
        required = {
            "one_hot",
            "hypothetical_contribs",
            "actual_contribs",
            "actual_position_contribs",
            "formal_additive_position_contribs",
            "window_ids",
            "frozen_row_indices",
            "formal_array_indices",
            "position_reconstruction_difference",
            "additivity_residual",
            "warning_categories",
            "warning_messages",
            "warning_multiplicities",
        }
        missing = required - set(saved.files)
        if missing:
            raise RuntimeError(f"Existing chunk {path} lacks keys: {sorted(missing)}")
        shape = (expected_rows, 4, SEQUENCE_LENGTH)
        if saved["one_hot"].shape != shape:
            raise RuntimeError(f"Unexpected one-hot shape in {path}")
        if saved["hypothetical_contribs"].shape != shape:
            raise RuntimeError(f"Unexpected hypothetical shape in {path}")
        if not np.array_equal(saved["window_ids"].astype(str), expected_ids):
            raise RuntimeError(f"Existing chunk {path} has different window IDs")
        if not np.isfinite(saved["hypothetical_contribs"]).all():
            raise RuntimeError(f"Existing chunk {path} contains non-finite values")


def compute_chunk(
    path,
    rows,
    frozen_indices,
    formal_indices,
    formal_additive,
    formal_logits,
    formal_expected_value,
    deep_explainer,
    background,
    background_np,
):
    one_hot = pilot.one_hot_encode(rows["sequence"].astype(str).tolist())
    hypothetical, warnings_seen = calculate_hypothetical_contribs(
        deep_explainer,
        one_hot,
        background,
        background_np,
    )
    actual = one_hot * hypothetical
    actual_position = actual.sum(axis=1)
    position_difference = actual_position - formal_additive
    shap_sum = actual_position.sum(axis=1)
    residual = formal_logits - formal_expected_value - shap_sum

    categories = np.asarray([key[0] for key in warnings_seen], dtype=str)
    messages = np.asarray([key[1] for key in warnings_seen], dtype=str)
    multiplicities = np.asarray(list(warnings_seen.values()), dtype=np.int32)

    atomic_write_npz(
        path,
        one_hot=one_hot,
        hypothetical_contribs=hypothetical,
        actual_contribs=actual.astype(np.float32),
        actual_position_contribs=actual_position.astype(np.float32),
        formal_additive_position_contribs=formal_additive.astype(np.float32),
        window_ids=rows["window_id"].to_numpy(dtype=str),
        frozen_row_indices=np.asarray(frozen_indices, dtype=np.int64),
        formal_array_indices=np.asarray(formal_indices, dtype=np.int64),
        position_reconstruction_difference=position_difference.astype(np.float32),
        additivity_residual=residual.astype(np.float32),
        warning_categories=categories,
        warning_messages=messages,
        warning_multiplicities=multiplicities,
    )


def combine_chunks(split_name, ordered_rows, chunk_paths):
    keys = [
        "one_hot",
        "hypothetical_contribs",
        "actual_contribs",
        "actual_position_contribs",
        "formal_additive_position_contribs",
        "window_ids",
        "frozen_row_indices",
        "formal_array_indices",
        "position_reconstruction_difference",
        "additivity_residual",
    ]
    collected = {key: [] for key in keys}
    warnings_seen = Counter()
    for path in chunk_paths:
        with np.load(path, allow_pickle=False) as saved:
            for key in keys:
                collected[key].append(saved[key])
            categories = saved["warning_categories"].astype(str)
            messages = saved["warning_messages"].astype(str)
            multiplicities = saved["warning_multiplicities"].astype(int)
            for category, message, count in zip(
                categories,
                messages,
                multiplicities,
            ):
                warnings_seen[(category, message)] += int(count)
    combined = {key: np.concatenate(values, axis=0) for key, values in collected.items()}

    expected_ids = ordered_rows["window_id"].to_numpy(dtype=str)
    if not np.array_equal(combined["window_ids"].astype(str), expected_ids):
        raise RuntimeError(f"Combined {split_name} input order is incorrect")
    if len(combined["window_ids"]) != EXPECTED_COUNTS[split_name]:
        raise RuntimeError(f"Combined {split_name} row count is incorrect")

    role = ROLE_NAMES[split_name]
    one_hot_path = OUTDIR / f"{role}_one_hot.npy"
    hypothetical_path = OUTDIR / f"{role}_hypothetical_contribs.npy"
    actual_path = OUTDIR / f"{role}_actual_contribs.npy"
    atomic_write_npy(one_hot_path, combined["one_hot"].astype(np.float32))
    atomic_write_npy(
        hypothetical_path,
        combined["hypothetical_contribs"].astype(np.float32),
    )
    atomic_write_npy(actual_path, combined["actual_contribs"].astype(np.float32))

    index_frame = ordered_rows[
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
    index_frame.insert(0, "tfmodisco_input_index", np.arange(len(index_frame)))
    index_frame.insert(1, "tfmodisco_role", role)
    index_frame.insert(2, "input_order_seed", INPUT_ORDER_SEED)
    index_frame["frozen_row_index"] = combined["frozen_row_indices"]
    index_frame["formal_array_index"] = combined["formal_array_indices"]
    pilot.atomic_write_dataframe(index_frame, OUTDIR / f"{role}_index.tsv")

    warning_frame = pd.DataFrame(
        [
            {
                "split": split_name,
                "warning_category": key[0],
                "warning_message": key[1],
                "count": count,
            }
            for key, count in sorted(warnings_seen.items())
        ],
        columns=["split", "warning_category", "warning_message", "count"],
    )
    pilot.atomic_write_dataframe(
        warning_frame,
        OUTDIR / f"{role}_warning_summary.tsv",
    )

    position_difference = combined["position_reconstruction_difference"].astype(float)
    residual = combined["additivity_residual"].astype(float)
    qc = {
        "role": role,
        "n_examples": int(len(index_frame)),
        "n_chunks": int(len(chunk_paths)),
        "one_hot_shape": list(combined["one_hot"].shape),
        "hypothetical_shape": list(combined["hypothetical_contribs"].shape),
        "actual_shape": list(combined["actual_contribs"].shape),
        "one_hot_valid": bool(np.all(combined["one_hot"].sum(axis=1) == 1.0)),
        "all_finite": bool(np.isfinite(combined["hypothetical_contribs"]).all()),
        "unique_window_ids": bool(
            len(np.unique(combined["window_ids"])) == len(index_frame)
        ),
        "position_reconstruction_mean_abs_error": float(
            np.mean(np.abs(position_difference))
        ),
        "position_reconstruction_max_abs_error": float(
            np.max(np.abs(position_difference))
        ),
        "additivity_mean_abs_residual": float(np.mean(np.abs(residual))),
        "additivity_max_abs_residual": float(np.max(np.abs(residual))),
        "warning_count": int(sum(warnings_seen.values())),
        "one_hot_file": str(one_hot_path),
        "hypothetical_file": str(hypothetical_path),
        "actual_file": str(actual_path),
        "index_file": str(OUTDIR / f"{role}_index.tsv"),
    }
    qc["status"] = (
        "pass"
        if qc["one_hot_valid"]
        and qc["all_finite"]
        and qc["unique_window_ids"]
        and qc["position_reconstruction_mean_abs_error"] <= 1e-6
        and qc["position_reconstruction_max_abs_error"] <= 1e-4
        and qc["additivity_mean_abs_residual"] <= 1e-3
        and qc["additivity_max_abs_residual"] <= 1e-2
        else "review"
    )
    pilot.atomic_write_json(qc, OUTDIR / f"{role}_qc.json")
    return combined, qc


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    if COMPLETE_FLAG.exists():
        print(f"TFMODISCO_INPUTS_ALREADY_COMPLETE\t{OUTDIR}", flush=True)
        return

    pilot.set_seed(PROJECTION_SEED)
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))))

    required = (
        pilot.FROZEN_TSV,
        pilot.MODEL_PATH,
        PILOT_SELECTION,
        FORMAL_DIR / "deepshap_val_positive_arrays.npz",
        FORMAL_DIR / "deepshap_test_positive_arrays.npz",
        FORMAL_DIR / "FORMAL_DEEPSHAP_COMPLETE",
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    frozen = pd.read_csv(pilot.FROZEN_TSV, sep="\t", low_memory=False)
    selection = pd.read_csv(PILOT_SELECTION, sep="\t")
    if len(frozen) != pilot.EXPECTED_FROZEN_ROWS:
        raise RuntimeError("Frozen row count changed")
    if not frozen["window_id"].is_unique:
        raise RuntimeError("Frozen window IDs are not unique")

    frozen_by_id = frozen.set_index("window_id", drop=False)
    background_ids = selection.loc[
        selection["pilot_role"] == "background_train_negative",
        "window_id",
    ].tolist()
    if len(background_ids) != EXPECTED_BACKGROUND:
        raise RuntimeError(f"Unexpected background count: {len(background_ids)}")
    background_rows = frozen_by_id.loc[background_ids].copy()
    if set(background_rows["split"]) != {"train"} or set(
        background_rows["y_binary"].astype(int)
    ) != {0}:
        raise RuntimeError("Background is not the pilot train-negative set")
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

    deep_explainer = PyTorchDeep(wrapped_model, background)
    expected_value = float(np.asarray(deep_explainer.expected_value).reshape(-1)[0])
    handles = deep_explainer.add_handles(
        deep_explainer.model,
        add_interim_values,
        deeplift_grad,
    )

    formal_data = {}
    try:
        for split_name in ("val", "test"):
            formal_path = FORMAL_DIR / f"deepshap_{split_name}_positive_arrays.npz"
            with np.load(formal_path, allow_pickle=False) as formal:
                formal_data[split_name] = {
                    "window_ids": formal["window_ids"].astype(str),
                    "one_hot": formal["one_hot"].astype(np.float32),
                    "additive_position": formal[
                        "additive_position_contributions"
                    ].astype(np.float32),
                    "logits": formal["pause_logit_difference"].astype(np.float32),
                    "expected_value": float(formal["expected_value"][0]),
                }
            data = formal_data[split_name]
            if len(data["window_ids"]) != EXPECTED_COUNTS[split_name]:
                raise RuntimeError(f"Unexpected formal {split_name} row count")
            if abs(data["expected_value"] - expected_value) > 1e-6:
                raise RuntimeError("Expected value changed from formal DeepSHAP")

        pilot_ids = selection.loc[
            selection["pilot_role"] == "explained_validation_positive",
            "window_id",
        ].astype(str).tolist()
        val_lookup = {
            window_id: index
            for index, window_id in enumerate(formal_data["val"]["window_ids"])
        }
        gate_indices = np.asarray([val_lookup[x] for x in pilot_ids], dtype=int)
        gate_one_hot = formal_data["val"]["one_hot"][gate_indices]
        gate_hypothetical, gate_warnings = calculate_hypothetical_contribs(
            deep_explainer,
            gate_one_hot,
            background,
            background_np,
        )
        gate_actual_position = (gate_one_hot * gate_hypothetical).sum(axis=1)
        gate_expected_position = formal_data["val"]["additive_position"][gate_indices]
        gate_difference = gate_actual_position - gate_expected_position
        gate_mean_abs = float(np.mean(np.abs(gate_difference)))
        gate_max_abs = float(np.max(np.abs(gate_difference)))
        gate_qc = {
            "status": "pass"
            if gate_mean_abs <= 1e-6 and gate_max_abs <= 1e-4
            else "fail",
            "n_examples": int(len(gate_indices)),
            "position_reconstruction_mean_abs_error": gate_mean_abs,
            "position_reconstruction_max_abs_error": gate_max_abs,
            "warning_count": int(sum(gate_warnings.values())),
        }
        pilot.atomic_write_json(gate_qc, OUTDIR / "hypothetical_projection_gate_qc.json")
        print(
            "HYPOTHETICAL_GATE\t"
            f"status={gate_qc['status']}\tmean_abs={gate_mean_abs:.10g}\t"
            f"max_abs={gate_max_abs:.10g}",
            flush=True,
        )
        if gate_qc["status"] != "pass":
            raise RuntimeError("Hypothetical projection failed the 100-sequence gate")

        split_outputs = {}
        for split_name in ("val", "test"):
            data = formal_data[split_name]
            formal_lookup = {
                window_id: index
                for index, window_id in enumerate(data["window_ids"])
            }
            candidates = frozen.loc[
                (frozen["split"] == split_name)
                & (frozen["y_binary"].astype(int) == 1)
            ].copy()
            if len(candidates) != EXPECTED_COUNTS[split_name]:
                raise RuntimeError(f"Unexpected {split_name} candidate count")

            rng = np.random.default_rng(INPUT_ORDER_SEED)
            permutation = rng.permutation(len(candidates))
            ordered_rows = candidates.iloc[permutation].copy()
            ordered_frozen_indices = ordered_rows.index.to_numpy(dtype=int)
            ordered_formal_indices = np.asarray(
                [formal_lookup[x] for x in ordered_rows["window_id"].astype(str)],
                dtype=int,
            )
            if not np.array_equal(
                data["window_ids"][ordered_formal_indices],
                ordered_rows["window_id"].to_numpy(dtype=str),
            ):
                raise RuntimeError(f"{split_name} formal-array alignment failed")

            n_chunks = (len(ordered_rows) + BATCH_SIZE - 1) // BATCH_SIZE
            chunk_paths = []
            print(
                f"split_start\t{split_name}\tn={len(ordered_rows)}\tchunks={n_chunks}",
                flush=True,
            )
            for chunk_index, start in enumerate(
                range(0, len(ordered_rows), BATCH_SIZE)
            ):
                end = min(start + BATCH_SIZE, len(ordered_rows))
                chunk_rows = ordered_rows.iloc[start:end].copy()
                chunk_frozen_indices = ordered_frozen_indices[start:end]
                chunk_formal_indices = ordered_formal_indices[start:end]
                chunk_path = CHUNK_DIR / (
                    f"{split_name}_hypothetical_chunk_{chunk_index:04d}.npz"
                )
                expected_ids = chunk_rows["window_id"].to_numpy(dtype=str)
                if chunk_path.exists():
                    validate_existing_chunk(chunk_path, expected_ids, len(chunk_rows))
                    action = "resumed"
                else:
                    compute_chunk(
                        chunk_path,
                        chunk_rows,
                        chunk_frozen_indices,
                        chunk_formal_indices,
                        data["additive_position"][chunk_formal_indices],
                        data["logits"][chunk_formal_indices],
                        data["expected_value"],
                        deep_explainer,
                        background,
                        background_np,
                    )
                    action = "computed"
                chunk_paths.append(chunk_path)
                print(
                    f"chunk\t{split_name}\t{chunk_index + 1}/{n_chunks}\t"
                    f"rows={start}:{end}\t{action}",
                    flush=True,
                )

            split_outputs[split_name] = combine_chunks(
                split_name,
                ordered_rows,
                chunk_paths,
            )
            print(
                f"split_done\t{split_name}\t"
                f"status={split_outputs[split_name][1]['status']}",
                flush=True,
            )
    finally:
        for handle in handles:
            handle.remove()
        deep_explainer.remove_attributes(deep_explainer.model)

    val_combined, val_qc = split_outputs["val"]
    test_combined, test_qc = split_outputs["test"]
    overlap = set(val_combined["window_ids"].astype(str)) & set(
        test_combined["window_ids"].astype(str)
    )
    command_template = (
        "# Install the official package only after explicit approval:\n"
        "# pip install modisco\n\n"
        "modisco motifs \\\n"
        f"  -s {OUTDIR / 'validation_discovery_one_hot.npy'} \\\n"
        f"  -a {OUTDIR / 'validation_discovery_hypothetical_contribs.npy'} \\\n"
        "  -w 201 \\\n"
        "  -n 20000 \\\n"
        f"  -o {OUTDIR / 'validation_discovery_modisco_results.h5'}\n"
    )
    command_path = OUTDIR / "tfmodisco_validation_command_template.sh"
    temp_command = command_path.with_suffix(".sh.tmp")
    temp_command.write_text(command_template, encoding="utf-8")
    os.replace(temp_command, command_path)

    summary = {
        "status": "pass"
        if gate_qc["status"] == "pass"
        and val_qc["status"] == "pass"
        and test_qc["status"] == "pass"
        and len(overlap) == 0
        else "review",
        "model_seed": MODEL_SEED,
        "projection_seed": PROJECTION_SEED,
        "input_order_seed": INPUT_ORDER_SEED,
        "model_path": str(pilot.MODEL_PATH),
        "formal_deepshap_dir": str(FORMAL_DIR),
        "background_source": "exact 100 train negatives used by DeepSHAP pilot",
        "n_background": EXPECTED_BACKGROUND,
        "expected_value": expected_value,
        "projection_formula": (
            "For each candidate base b and position p, average over references r: "
            "multiplier[b,p,r] - sum_c(multiplier[c,p,r] * reference[c,p,r])"
        ),
        "tfmodisco_actual_formula": "actual_contribs = one_hot * hypothetical_contribs",
        "validation_discovery": val_qc,
        "test_confirmation": test_qc,
        "validation_test_window_id_overlap": int(len(overlap)),
        "pilot_gate": gate_qc,
        "official_cli_shape": ["n_examples", 4, 201],
        "recommended_window_argument": 201,
        "modisco_installed_in_ai": False,
        "python": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "shap_version": shap.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "output_dir": str(OUTDIR),
        "command_template": str(command_path),
    }
    pilot.atomic_write_json(summary, OUTDIR / "tfmodisco_input_qc_summary.json")
    COMPLETE_FLAG.write_text("complete\n", encoding="utf-8")

    print("TFMODISCO_INPUT_PREPARATION_DONE", flush=True)
    print(f"status\t{summary['status']}", flush=True)
    print(f"val_n\t{val_qc['n_examples']}", flush=True)
    print(f"test_n\t{test_qc['n_examples']}", flush=True)
    print(
        "val_reconstruction_max_abs\t"
        f"{val_qc['position_reconstruction_max_abs_error']:.10g}",
        flush=True,
    )
    print(
        "test_reconstruction_max_abs\t"
        f"{test_qc['position_reconstruction_max_abs_error']:.10g}",
        flush=True,
    )
    print(f"output_dir\t{OUTDIR}", flush=True)


if __name__ == "__main__":
    main()
