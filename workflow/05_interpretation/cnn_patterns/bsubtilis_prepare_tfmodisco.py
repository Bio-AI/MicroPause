#!/usr/bin/env python3
"""Prepare locked TF-MoDISco hypothetical-contribution inputs for B. subtilis."""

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
from shap.explainers._deep.deep_pytorch import PyTorchDeep, add_interim_values, deeplift_grad


PROJECT_ROOT = Path(os.environ.get("PAUSING_PROJECT_ROOT", "/data/szhao_data/03_xijun"))
DEEPSHAP_SCRIPT = PROJECT_ROOT / "03_workflow/05_interpretation/cnn_patterns/bsubtilis_deepshap.py"
DEEPSHAP_SCRIPT_SHA256 = "a2668a21cc2d7ae6694be576aa3b9a1501011c788b3c107fd111c65b9303e5a0"
MODEL_DIR = PROJECT_ROOT / "05_results/02_models/bsubtilis/cnn/seed42"
FORMAL_DIR = MODEL_DIR / "deepshap_formal_val_test_v1"
BACKGROUND_SELECTION = FORMAL_DIR / "deepshap_formal_background_selection.tsv"
FORMAL_COMPLETE = FORMAL_DIR / "FORMAL_DEEPSHAP_COMPLETE"
FORMAL_MANIFEST = FORMAL_DIR / "deepshap_manifest.json"
FORMAL_QC = FORMAL_DIR / "deepshap_formal_qc_summary.json"

EXPECTED_HASHES = {
    BACKGROUND_SELECTION: "b4d7139b587cf01a84450b23aa470bbf97bb9e3cc7887ab352c3b717698cc7a0",
    FORMAL_DIR / "deepshap_val_positive_arrays.npz": "01ccc7099a945dc9e2387685f41f21c91a6d89e3dfa18db2831dc3cee842615b",
    FORMAL_DIR / "deepshap_test_positive_arrays.npz": "6e57ec1070b2148749b33b2fd6fa956691d3e395c15b2f5dd1b8e16167014581",
    FORMAL_QC: "fbb0e194cee4af6064f62680e3edbfd2b29ca94637c16f6eeb1ed7a07ffccde8",
}

MODEL_SEED = 42
PROJECTION_SEED = 42
INPUT_ORDER_SEED = 42
GATE_SEED = 42
BATCH_SIZE = 100
GATE_ROWS = 100
EXPECTED_BACKGROUND = 100
EXPECTED_COUNTS = {"val": 3226, "test": 3381}
SEQUENCE_LENGTH = 201
ROLE_NAMES = {"val": "validation_discovery", "test": "test_confirmation"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_npz(path: Path, **arrays) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(tmp, path)


def atomic_npy(path: Path, array: np.ndarray) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    os.replace(tmp, path)


def atomic_tsv(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, path)


def atomic_json(payload: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def load_deepshap_module():
    if not DEEPSHAP_SCRIPT.is_file() or DEEPSHAP_SCRIPT.is_symlink():
        raise RuntimeError("Locked B. subtilis DeepSHAP script missing or symlinked")
    if sha256(DEEPSHAP_SCRIPT) != DEEPSHAP_SCRIPT_SHA256:
        raise RuntimeError("Locked B. subtilis DeepSHAP script SHA256 changed")
    spec = importlib.util.spec_from_file_location("locked_bsub_deepshap", DEEPSHAP_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def warning_counter(caught) -> Counter:
    return Counter((item.category.__name__, str(item.message)) for item in caught)


def calculate_hypothetical_contribs(deep_explainer, inputs_np, background, background_np):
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
                f"Unexpected multiplier shape {multipliers.shape}; expected {background_np.shape}"
            )
        reference_projection = np.sum(multipliers * background_np, axis=1, keepdims=True)
        hypothetical[row_index] = np.mean(
            multipliers - reference_projection, axis=0
        ).astype(np.float32)
    return hypothetical, warnings_seen


def validate_chunk(path: Path, expected_ids: np.ndarray, expected_frozen: np.ndarray) -> None:
    with np.load(path, allow_pickle=False) as saved:
        required = {
            "one_hot", "hypothetical_contribs", "actual_contribs",
            "actual_position_contribs", "formal_additive_position_contribs",
            "window_ids", "frozen_row_indices", "formal_array_indices",
            "position_reconstruction_difference", "additivity_residual",
            "warning_categories", "warning_messages", "warning_multiplicities",
        }
        missing = required - set(saved.files)
        if missing:
            raise RuntimeError(f"Existing chunk lacks keys: {path}: {sorted(missing)}")
        shape = (len(expected_ids), 4, SEQUENCE_LENGTH)
        if saved["one_hot"].shape != shape or saved["hypothetical_contribs"].shape != shape:
            raise RuntimeError(f"Existing chunk shape mismatch: {path}")
        if not np.array_equal(saved["window_ids"].astype(str), expected_ids.astype(str)):
            raise RuntimeError(f"Existing chunk window IDs differ: {path}")
        if not np.array_equal(saved["frozen_row_indices"].astype(int), expected_frozen.astype(int)):
            raise RuntimeError(f"Existing chunk frozen indices differ: {path}")
        if not np.isfinite(saved["hypothetical_contribs"]).all():
            raise RuntimeError(f"Existing chunk contains non-finite values: {path}")


def compute_chunk(
    path: Path,
    rows: pd.DataFrame,
    formal_indices: np.ndarray,
    formal_additive: np.ndarray,
    formal_logits: np.ndarray,
    formal_expected_value: float,
    deep_explainer,
    background: torch.Tensor,
    background_np: np.ndarray,
    engine,
) -> None:
    one_hot = engine.encode_sequences(rows["sequence"].astype(str).tolist())
    hypothetical, warnings_seen = calculate_hypothetical_contribs(
        deep_explainer, one_hot, background, background_np
    )
    actual = one_hot * hypothetical
    actual_position = actual.sum(axis=1)
    difference = actual_position - formal_additive
    shap_sum = actual_position.sum(axis=1)
    residual = formal_logits - formal_expected_value - shap_sum
    atomic_npz(
        path,
        one_hot=one_hot.astype(np.float32),
        hypothetical_contribs=hypothetical.astype(np.float32),
        actual_contribs=actual.astype(np.float32),
        actual_position_contribs=actual_position.astype(np.float32),
        formal_additive_position_contribs=formal_additive.astype(np.float32),
        window_ids=rows["window_id"].to_numpy(dtype=str),
        frozen_row_indices=rows["frozen_row_index"].to_numpy(dtype=np.int64),
        formal_array_indices=np.asarray(formal_indices, dtype=np.int64),
        position_reconstruction_difference=difference.astype(np.float32),
        additivity_residual=residual.astype(np.float32),
        warning_categories=np.asarray([key[0] for key in warnings_seen], dtype=str),
        warning_messages=np.asarray([key[1] for key in warnings_seen], dtype=str),
        warning_multiplicities=np.asarray(list(warnings_seen.values()), dtype=np.int32),
    )


def combine_chunks(
    split_name: str,
    ordered_rows: pd.DataFrame,
    chunk_paths: list[Path],
    workdir: Path,
    final_outdir: Path,
) -> tuple[dict, dict]:
    keys = [
        "one_hot", "hypothetical_contribs", "actual_contribs",
        "actual_position_contribs", "formal_additive_position_contribs",
        "window_ids", "frozen_row_indices", "formal_array_indices",
        "position_reconstruction_difference", "additivity_residual",
    ]
    collected = {key: [] for key in keys}
    warnings_seen = Counter()
    for path in chunk_paths:
        with np.load(path, allow_pickle=False) as saved:
            for key in keys:
                collected[key].append(saved[key])
            for category, message, count in zip(
                saved["warning_categories"].astype(str),
                saved["warning_messages"].astype(str),
                saved["warning_multiplicities"].astype(int),
            ):
                warnings_seen[(category, message)] += int(count)
    combined = {key: np.concatenate(values, axis=0) for key, values in collected.items()}
    expected_ids = ordered_rows["window_id"].to_numpy(dtype=str)
    if len(expected_ids) != EXPECTED_COUNTS[split_name]:
        raise RuntimeError(f"Unexpected combined count for {split_name}")
    if not np.array_equal(combined["window_ids"].astype(str), expected_ids):
        raise RuntimeError(f"Combined input order mismatch for {split_name}")
    role = ROLE_NAMES[split_name]
    filenames = {
        "one_hot": f"{role}_one_hot.npy",
        "hypothetical": f"{role}_hypothetical_contribs.npy",
        "actual": f"{role}_actual_contribs.npy",
        "index": f"{role}_index.tsv",
    }
    atomic_npy(workdir / filenames["one_hot"], combined["one_hot"].astype(np.float32))
    atomic_npy(
        workdir / filenames["hypothetical"],
        combined["hypothetical_contribs"].astype(np.float32),
    )
    atomic_npy(workdir / filenames["actual"], combined["actual_contribs"].astype(np.float32))
    index_columns = [
        "original_row_index", "window_id", "split", "y_binary", "chrom",
        "start", "end", "strand", "center_1based", "event_id", "matched_positive_id",
    ]
    index_frame = ordered_rows[index_columns].reset_index(drop=True).copy()
    index_frame.insert(0, "tfmodisco_input_index", np.arange(len(index_frame)))
    index_frame.insert(1, "tfmodisco_role", role)
    index_frame.insert(2, "input_order_seed", INPUT_ORDER_SEED)
    index_frame["frozen_row_index"] = combined["frozen_row_indices"]
    index_frame["formal_array_index"] = combined["formal_array_indices"]
    atomic_tsv(index_frame, workdir / filenames["index"])
    warning_frame = pd.DataFrame(
        [
            {"split": split_name, "warning_category": key[0], "warning_message": key[1], "count": count}
            for key, count in sorted(warnings_seen.items())
        ],
        columns=["split", "warning_category", "warning_message", "count"],
    )
    atomic_tsv(warning_frame, workdir / f"{role}_warning_summary.tsv")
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
        "unique_window_ids": bool(len(np.unique(combined["window_ids"])) == len(index_frame)),
        "position_reconstruction_mean_abs_error": float(np.mean(np.abs(position_difference))),
        "position_reconstruction_max_abs_error": float(np.max(np.abs(position_difference))),
        "additivity_mean_abs_residual": float(np.mean(np.abs(residual))),
        "additivity_max_abs_residual": float(np.max(np.abs(residual))),
        "warning_count": int(sum(warnings_seen.values())),
        "one_hot_file": str(final_outdir / filenames["one_hot"]),
        "hypothetical_file": str(final_outdir / filenames["hypothetical"]),
        "actual_file": str(final_outdir / filenames["actual"]),
        "index_file": str(final_outdir / filenames["index"]),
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
    atomic_json(qc, workdir / f"{role}_qc.json")
    return combined, qc


def validate_resume_manifest(workdir: Path, gate_indices: np.ndarray) -> None:
    payload = {
        "analysis": "B. subtilis TF-MoDISco hypothetical-contribution input preparation",
        "model_seed": MODEL_SEED,
        "projection_seed": PROJECTION_SEED,
        "input_order_seed": INPUT_ORDER_SEED,
        "gate_seed": GATE_SEED,
        "gate_formal_val_indices": gate_indices.tolist(),
        "batch_size": BATCH_SIZE,
        "expected_counts": EXPECTED_COUNTS,
        "input_sha256": {
            str(DEEPSHAP_SCRIPT): DEEPSHAP_SCRIPT_SHA256,
            **{str(path): value for path, value in EXPECTED_HASHES.items()},
        },
    }
    path = workdir / "run_manifest_initial.json"
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing != payload:
            raise RuntimeError("Existing work manifest differs; refusing unsafe resume")
    else:
        atomic_json(payload, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--final-outdir", required=True, type=Path)
    args = parser.parse_args()
    workdir = args.workdir.resolve()
    final_outdir = args.final_outdir.resolve()
    if workdir.parent != FORMAL_DIR.resolve() or final_outdir.parent != FORMAL_DIR.resolve():
        raise RuntimeError("TF-MoDISco input output escaped formal DeepSHAP directory")
    if workdir.name != "tfmodisco_inputs_hypothetical_v1.work":
        raise RuntimeError(f"Unexpected work directory name: {workdir.name}")
    if final_outdir.name != "tfmodisco_inputs_hypothetical_v1":
        raise RuntimeError(f"Unexpected final directory name: {final_outdir.name}")
    if final_outdir.exists():
        raise FileExistsError(f"Refusing to overwrite final output: {final_outdir}")
    if workdir.exists() and workdir.is_symlink():
        raise RuntimeError("Refusing symlink work directory")
    if not FORMAL_COMPLETE.is_file() or FORMAL_COMPLETE.read_text().strip() != "PASS":
        raise RuntimeError("Formal DeepSHAP completion marker missing or invalid")
    for path, expected_hash in EXPECTED_HASHES.items():
        if not path.is_file() or path.is_symlink() or sha256(path) != expected_hash:
            raise RuntimeError(f"Locked DeepSHAP input changed: {path}")
    with FORMAL_MANIFEST.open(encoding="utf-8") as handle:
        formal_manifest = json.load(handle)
    with FORMAL_QC.open(encoding="utf-8") as handle:
        formal_qc = json.load(handle)
    if formal_manifest.get("status") != "pass" or formal_qc.get("status") != "pass":
        raise RuntimeError("Formal DeepSHAP manifest/QC is not pass")

    deepshap = load_deepshap_module()
    engine = deepshap.load_engine()
    engine.set_seed(PROJECTION_SEED)
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))))
    frozen, _, checkpoint, model = deepshap.load_and_validate_inputs(engine)
    background_selection = pd.read_csv(BACKGROUND_SELECTION, sep="\t")
    if len(background_selection) != EXPECTED_BACKGROUND:
        raise RuntimeError("Unexpected background count")
    if set(background_selection["split"].astype(str)) != {"train"} or set(background_selection["y_binary"].astype(int)) != {0}:
        raise RuntimeError("Background is not train-negative only")
    frozen_by_id = frozen.set_index("window_id", drop=False)
    background_rows = frozen_by_id.loc[background_selection["window_id"].astype(str)].copy()
    background_np = engine.encode_sequences(background_rows["sequence"].astype(str).tolist())
    background = torch.from_numpy(background_np)
    wrapped_model = deepshap.PauseLogitDifference(model)
    wrapped_model.eval()
    deep_explainer = PyTorchDeep(wrapped_model, background)
    expected_value = float(np.asarray(deep_explainer.expected_value).reshape(-1)[0])
    if abs(expected_value - float(formal_qc["expected_value"])) > 1e-6:
        raise RuntimeError("Expected value differs from formal DeepSHAP")

    formal_data = {}
    for split_name in ("val", "test"):
        path = FORMAL_DIR / f"deepshap_{split_name}_positive_arrays.npz"
        with np.load(path, allow_pickle=False) as formal:
            formal_data[split_name] = {
                "window_ids": formal["window_ids"].astype(str),
                "one_hot": formal["one_hot"].astype(np.float32),
                "additive_position": formal["additive_position_contributions"].astype(np.float32),
                "logits": formal["pause_logit_difference"].astype(np.float32),
                "expected_value": float(formal["expected_value"][0]),
            }
        if len(formal_data[split_name]["window_ids"]) != EXPECTED_COUNTS[split_name]:
            raise RuntimeError(f"Unexpected formal count for {split_name}")
        if abs(formal_data[split_name]["expected_value"] - expected_value) > 1e-6:
            raise RuntimeError(f"Expected value changed for {split_name}")

    gate_rng = np.random.default_rng(GATE_SEED)
    gate_indices = np.sort(gate_rng.choice(EXPECTED_COUNTS["val"], size=GATE_ROWS, replace=False))
    workdir.mkdir(mode=0o750, exist_ok=True)
    chunk_dir = workdir / "chunks"
    chunk_dir.mkdir(mode=0o750, exist_ok=True)
    validate_resume_manifest(workdir, gate_indices)

    handles = deep_explainer.add_handles(deep_explainer.model, add_interim_values, deeplift_grad)
    split_outputs = {}
    try:
        gate_one_hot = formal_data["val"]["one_hot"][gate_indices]
        gate_hypothetical, gate_warnings = calculate_hypothetical_contribs(
            deep_explainer, gate_one_hot, background, background_np
        )
        gate_actual_position = (gate_one_hot * gate_hypothetical).sum(axis=1)
        gate_difference = gate_actual_position - formal_data["val"]["additive_position"][gate_indices]
        gate_mean_abs = float(np.mean(np.abs(gate_difference)))
        gate_max_abs = float(np.max(np.abs(gate_difference)))
        gate_qc = {
            "status": "pass" if gate_mean_abs <= 1e-6 and gate_max_abs <= 1e-4 else "fail",
            "selection_rule": "100 validation positives sampled without replacement by default_rng(42), then sorted",
            "n_examples": GATE_ROWS,
            "position_reconstruction_mean_abs_error": gate_mean_abs,
            "position_reconstruction_max_abs_error": gate_max_abs,
            "warning_count": int(sum(gate_warnings.values())),
        }
        atomic_json(gate_qc, workdir / "hypothetical_projection_gate_qc.json")
        print(f"HYPOTHETICAL_GATE\tstatus={gate_qc['status']}\tmean_abs={gate_mean_abs:.10g}\tmax_abs={gate_max_abs:.10g}", flush=True)
        if gate_qc["status"] != "pass":
            raise RuntimeError("Hypothetical projection gate failed")

        for split_name in ("val", "test"):
            data = formal_data[split_name]
            formal_lookup = {window_id: index for index, window_id in enumerate(data["window_ids"])}
            candidates = frozen.loc[
                (frozen["split"].astype(str) == split_name)
                & (frozen["y_binary"].astype(int) == 1)
            ].copy()
            if len(candidates) != EXPECTED_COUNTS[split_name]:
                raise RuntimeError(f"Unexpected candidate count for {split_name}")
            rng = np.random.default_rng(INPUT_ORDER_SEED)
            permutation = rng.permutation(len(candidates))
            ordered_rows = candidates.iloc[permutation].copy()
            ordered_formal_indices = np.asarray(
                [formal_lookup[x] for x in ordered_rows["window_id"].astype(str)], dtype=int
            )
            if not np.array_equal(data["window_ids"][ordered_formal_indices], ordered_rows["window_id"].to_numpy(dtype=str)):
                raise RuntimeError(f"Formal-array alignment failed for {split_name}")
            n_chunks = (len(ordered_rows) + BATCH_SIZE - 1) // BATCH_SIZE
            chunk_paths = []
            print(f"split_start\t{split_name}\tn={len(ordered_rows)}\tchunks={n_chunks}", flush=True)
            for chunk_index, start in enumerate(range(0, len(ordered_rows), BATCH_SIZE)):
                end = min(start + BATCH_SIZE, len(ordered_rows))
                chunk_rows = ordered_rows.iloc[start:end].copy()
                chunk_formal_indices = ordered_formal_indices[start:end]
                chunk_path = chunk_dir / f"{split_name}_hypothetical_chunk_{chunk_index:04d}.npz"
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
                        chunk_formal_indices,
                        data["additive_position"][chunk_formal_indices],
                        data["logits"][chunk_formal_indices],
                        data["expected_value"],
                        deep_explainer,
                        background,
                        background_np,
                        engine,
                    )
                    action = "computed"
                chunk_paths.append(chunk_path)
                print(f"chunk\t{split_name}\t{chunk_index + 1}/{n_chunks}\trows={start}:{end}\t{action}", flush=True)
            split_outputs[split_name] = combine_chunks(
                split_name, ordered_rows, chunk_paths, workdir, final_outdir
            )
            print(f"split_done\t{split_name}\tstatus={split_outputs[split_name][1]['status']}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
        deep_explainer.remove_attributes(deep_explainer.model)

    val_combined, val_qc = split_outputs["val"]
    test_combined, test_qc = split_outputs["test"]
    overlap = set(val_combined["window_ids"].astype(str)) & set(test_combined["window_ids"].astype(str))
    command_path = workdir / "tfmodisco_validation_command_template.sh"
    command_text = (
        "#!/usr/bin/env bash\n"
        "# Run in the existing tfmodisco conda environment after separate approval.\n"
        "modisco motifs \\\n"
        f"  -s {final_outdir / 'validation_discovery_one_hot.npy'} \\\n"
        f"  -a {final_outdir / 'validation_discovery_hypothetical_contribs.npy'} \\\n"
        "  -w 201 \\\n"
        "  -n 20000 \\\n"
        f"  -o {final_outdir / 'validation_discovery_modisco_results.h5'}\n"
    )
    command_path.write_text(command_text, encoding="utf-8")
    summary = {
        "status": "pass"
        if gate_qc["status"] == "pass" and val_qc["status"] == "pass" and test_qc["status"] == "pass" and len(overlap) == 0
        else "review",
        "species": "Bacillus subtilis 168",
        "model_seed": MODEL_SEED,
        "projection_seed": PROJECTION_SEED,
        "input_order_seed": INPUT_ORDER_SEED,
        "model_path": str(deepshap.MODEL_PATH),
        "formal_deepshap_dir": str(FORMAL_DIR),
        "background_source": "exact 100 train negatives used by formal B. subtilis DeepSHAP",
        "n_background": EXPECTED_BACKGROUND,
        "expected_value": expected_value,
        "projection_formula": "For candidate base b and position p, average over references r: multiplier[b,p,r] - sum_c(multiplier[c,p,r] * reference[c,p,r])",
        "tfmodisco_actual_formula": "actual_contribs = one_hot * hypothetical_contribs",
        "validation_discovery": val_qc,
        "test_confirmation": test_qc,
        "validation_test_window_id_overlap": int(len(overlap)),
        "projection_gate": gate_qc,
        "official_cli_shape": ["n_examples", 4, 201],
        "recommended_window_argument": 201,
        "python": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "shap_version": shap.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "output_dir": str(final_outdir),
        "command_template": str(final_outdir / command_path.name),
    }
    atomic_json(summary, workdir / "tfmodisco_input_qc_summary.json")
    main_outputs = [
        workdir / "hypothetical_projection_gate_qc.json",
        workdir / "validation_discovery_one_hot.npy",
        workdir / "validation_discovery_hypothetical_contribs.npy",
        workdir / "validation_discovery_actual_contribs.npy",
        workdir / "validation_discovery_index.tsv",
        workdir / "validation_discovery_qc.json",
        workdir / "test_confirmation_one_hot.npy",
        workdir / "test_confirmation_hypothetical_contribs.npy",
        workdir / "test_confirmation_actual_contribs.npy",
        workdir / "test_confirmation_index.tsv",
        workdir / "test_confirmation_qc.json",
        workdir / "tfmodisco_input_qc_summary.json",
        command_path,
    ]
    for path in main_outputs:
        if not path.is_file():
            raise RuntimeError(f"Missing output: {path}")
    output_manifest = {
        "status": summary["status"],
        "species": "Bacillus subtilis 168",
        "validation_examples": EXPECTED_COUNTS["val"],
        "test_examples": EXPECTED_COUNTS["test"],
        "chunk_count": len(list(chunk_dir.glob("*.npz"))),
        "input_sha256": {
            str(DEEPSHAP_SCRIPT): DEEPSHAP_SCRIPT_SHA256,
            **{str(path): value for path, value in EXPECTED_HASHES.items()},
        },
        "output_sha256": {path.name: sha256(path) for path in main_outputs},
    }
    atomic_json(output_manifest, workdir / "tfmodisco_input_manifest.json")
    (workdir / "TFMODISCO_INPUTS_COMPLETE").write_text("PASS\n", encoding="utf-8")
    if summary["status"] != "pass":
        raise RuntimeError("TF-MoDISco input QC is review; refusing finalization")
    if final_outdir.exists():
        raise FileExistsError(f"Final output appeared during run: {final_outdir}")
    os.replace(workdir, final_outdir)
    print("BSUB_TFMODISCO_INPUT_PREPARATION_DONE", flush=True)
    print(f"status\t{summary['status']}", flush=True)
    print(f"val_n\t{val_qc['n_examples']}", flush=True)
    print(f"test_n\t{test_qc['n_examples']}", flush=True)
    print(f"val_reconstruction_max_abs\t{val_qc['position_reconstruction_max_abs_error']:.10g}", flush=True)
    print(f"test_reconstruction_max_abs\t{test_qc['position_reconstruction_max_abs_error']:.10g}", flush=True)
    print(f"output_dir\t{final_outdir}", flush=True)


if __name__ == "__main__":
    main()
