#!/usr/bin/env python3
"""Run the frozen E. coli independent-Test TF-MoDISco confirmation."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import random
from pathlib import Path

import h5py
import modiscolite
import numpy as np
import pandas as pd


ROOT = Path(os.environ.get("PAUSING_PROJECT_ROOT", "/data/szhao_data/03_xijun"))
EXPECTED_N = 5190
EXPECTED_SHAPE = (EXPECTED_N, 4, 201)
EXPECTED_HASHES = {
    "test_confirmation_one_hot.npy": "24f97cc001fd3658cd0ed4daa2b63aeba9da0176d1bc0bf65db75c9905ebca4c",
    "test_confirmation_hypothetical_contribs.npy": "6602a95df7ba964fbaf02eecf06a6fbf02b33670eb5564a7713f853a356b1c0b",
    "test_confirmation_index.tsv": "15968dff15e8b4afeb66e3b4112082718c3c3494770d9a788ef8f9ac3f75c294",
}
LEGACY_H5_SHA256 = "76e3994b0c4db7ed7d90d15ab9127595a34a07681693d9a8613d60707771cbcd"
PARAMETERS = {
    "full_input_window": 201,
    "max_seqlets_per_metacluster": 20000,
    "sliding_window_size": 20,
    "flank_size": 5,
    "trim_to_window_size": 30,
    "initial_flank_to_add": 10,
    "final_flank_to_add": 0,
    "target_seqlet_fdr": 0.05,
    "n_leiden_runs": 2,
    "input_order_seed": 42,
    "python_random_seed": 42,
    "numpy_random_seed": 42,
    "internal_laplacian_null_seed": 1234,
    "internal_leiden_seeds": [100, 200],
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def controlled(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    root = ROOT.resolve(strict=True)
    if resolved != root and root not in resolved.parents:
        raise SystemExit(f"out-of-scope path: {resolved}")
    return resolved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--validation-dir", required=True, type=Path)
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--final-outdir", required=True, type=Path)
    parser.add_argument("--slurm-job-id", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = controlled(args.input_dir)
    validation_dir = controlled(args.validation_dir)
    workdir = controlled(args.workdir)
    final_outdir = controlled(args.final_outdir)
    if any(path.is_symlink() for path in (input_dir, validation_dir)):
        raise SystemExit("symlink input directory refused")
    if workdir.exists() or final_outdir.exists() or workdir.is_symlink() or final_outdir.is_symlink():
        raise SystemExit("work or formal output directory already exists")

    validation_marker = validation_dir / "TFMODISCO_VALIDATION_DISCOVERY_COMPLETE"
    validation_parameters = validation_dir / "parameters.json"
    if not validation_marker.read_text(encoding="utf-8").strip().startswith("PASS"):
        raise SystemExit("Validation TF-MoDISco marker is not PASS")
    frozen = json.loads(validation_parameters.read_text(encoding="utf-8"))
    for key, expected in PARAMETERS.items():
        if frozen.get(key) != expected:
            raise SystemExit(f"Validation parameter mismatch: {key}")

    paths = {name: input_dir / name for name in EXPECTED_HASHES}
    for name, path in paths.items():
        if not path.is_file() or path.is_symlink():
            raise SystemExit(f"invalid input: {path}")
        observed = digest(path)
        if observed != EXPECTED_HASHES[name]:
            raise SystemExit(f"input hash mismatch: {name}")

    one_hot_raw = np.load(paths["test_confirmation_one_hot.npy"])
    hypothetical_raw = np.load(paths["test_confirmation_hypothetical_contribs.npy"])
    index = pd.read_csv(paths["test_confirmation_index.tsv"], sep="\t")
    preflight = {
        "status": "pass",
        "expected_shape": list(EXPECTED_SHAPE),
        "one_hot_shape": list(one_hot_raw.shape),
        "hypothetical_shape": list(hypothetical_raw.shape),
        "index_rows": int(len(index)),
        "one_hot_binary": bool(np.isin(one_hot_raw, [0.0, 1.0]).all()),
        "one_hot_channel_sum_one": bool(np.allclose(one_hot_raw.sum(axis=1), 1.0)),
        "all_finite": bool(np.isfinite(one_hot_raw).all() and np.isfinite(hypothetical_raw).all()),
        "unique_window_ids": bool(index["window_id"].is_unique),
        "all_positive": bool((index["y_binary"] == 1).all()),
        "input_order_seed_values": sorted(int(x) for x in index["input_order_seed"].unique()),
        "input_sha256": EXPECTED_HASHES,
    }
    valid = (
        one_hot_raw.shape == EXPECTED_SHAPE
        and hypothetical_raw.shape == EXPECTED_SHAPE
        and len(index) == EXPECTED_N
        and all(preflight[key] for key in ("one_hot_binary", "one_hot_channel_sum_one", "all_finite", "unique_window_ids", "all_positive"))
        and preflight["input_order_seed_values"] == [42]
    )
    if not valid:
        preflight["status"] = "fail"
        raise SystemExit("TF-MoDISco Test input preflight failed")

    workdir.mkdir(parents=False, exist_ok=False)
    (workdir / "preflight_qc.json").write_text(json.dumps(preflight, indent=2) + "\n", encoding="utf-8")
    run_parameters = {
        "frozen_from": str(validation_parameters),
        "parameters_frozen_from_validation": True,
        "execution_interface": "modiscolite.tfmodisco.TFMoDISco",
        **PARAMETERS,
    }
    (workdir / "parameters.json").write_text(json.dumps(run_parameters, indent=2) + "\n", encoding="utf-8")

    random.seed(42)
    np.random.seed(42)
    one_hot = np.ascontiguousarray(one_hot_raw.transpose(0, 2, 1), dtype=np.float32)
    hypothetical = np.ascontiguousarray(hypothetical_raw.transpose(0, 2, 1), dtype=np.float32)
    positive, negative = modiscolite.tfmodisco.TFMoDISco(
        hypothetical_contribs=hypothetical,
        one_hot=one_hot,
        max_seqlets_per_metacluster=20000,
        sliding_window_size=20,
        flank_size=5,
        trim_to_window_size=30,
        initial_flank_to_add=10,
        final_flank_to_add=0,
        target_seqlet_fdr=0.05,
        n_leiden_runs=2,
        verbose=True,
    )
    output_h5 = workdir / "test_confirmation_modisco_results.h5"
    modiscolite.io.save_hdf5(str(output_h5), positive, negative, window_size=201)

    rows = []
    with h5py.File(output_h5, "r") as handle:
        saved_window = int(handle.attrs["window_size"])
        top_keys = sorted(handle.keys())
        for cluster in ("pos_patterns", "neg_patterns"):
            if cluster not in handle:
                continue
            names = sorted((x for x in handle[cluster] if x.startswith("pattern_")), key=lambda x: int(x.rsplit("_", 1)[1]))
            for name in names:
                pattern = handle[cluster][name]
                seqlets = pattern["seqlets"]
                starts = seqlets["start"][...].astype(int)
                ends = seqlets["end"][...].astype(int)
                examples = seqlets["example_idx"][...].astype(int)
                stored_n = int(np.ravel(seqlets["n_seqlets"][...])[0])
                checks = bool(
                    stored_n == len(starts) == len(ends) == len(examples)
                    and np.all((starts >= 0) & (ends <= 201) & (ends > starts))
                    and np.all((examples >= 0) & (examples < len(index)))
                )
                rows.append({"metacluster": cluster, "pattern": name, "n_seqlets": stored_n, "checks_pass": checks})
    table = pd.DataFrame(rows)
    table.to_csv(workdir / "pattern_seqlet_qc.tsv", sep="\t", index=False)
    positive_count = int((table["metacluster"] == "pos_patterns").sum())
    negative_count = int((table["metacluster"] == "neg_patterns").sum())
    retained = int(table.loc[table["metacluster"] == "pos_patterns", "n_seqlets"].sum())
    status = bool(saved_window == 201 and positive_count == 7 and negative_count == 0 and retained == 2848 and table["checks_pass"].all())
    summary = {
        "status": "pass" if status else "fail",
        "species": "Escherichia coli MG1655",
        "role": "independent_test_confirmation",
        "slurm_job_id": str(args.slurm_job_id),
        "modisco_version": importlib.metadata.version("modisco"),
        "test_examples": len(index),
        "full_input_shape": list(one_hot.shape),
        "saved_window_size": saved_window,
        "top_level_keys": top_keys,
        "positive_patterns": positive_count,
        "negative_patterns": negative_count,
        "retained_positive_seqlets": retained,
        "all_pattern_qc_checks_pass": bool(table["checks_pass"].all()),
        "output_h5_sha256": digest(output_h5),
        "legacy_frozen_h5_sha256": LEGACY_H5_SHA256,
        "exact_h5_hash_match": digest(output_h5) == LEGACY_H5_SHA256,
    }
    (workdir / "tfmodisco_run_qc.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not status:
        raise SystemExit("TF-MoDISco Test output QC failed")
    (workdir / "TFMODISCO_TEST_CONFIRMATION_COMPLETE").write_text("PASS\n", encoding="utf-8")
    os.replace(workdir, final_outdir)
    print(json.dumps(summary, indent=2))
    print(f"output_dir\t{final_outdir}")


if __name__ == "__main__":
    main()
