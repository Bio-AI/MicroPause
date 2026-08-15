#!/usr/bin/env python3
"""Run formal independent test TF-MoDISco confirmation for B. subtilis."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import h5py
import modiscolite
import numpy as np
import pandas as pd


EXPECTED_N = 3381
EXPECTED_SHAPE = (EXPECTED_N, 4, 201)
EXPECTED_HASHES = {
    "test_confirmation_one_hot.npy": "779c308851006c65769f1fb1dde613f6d1c4ea2c2f3f72b2d2c42c670766c504",
    "test_confirmation_hypothetical_contribs.npy": "c6e439b37aef310d9fe153053d4a08585ff7c4cd71080aeecf3f55fdd2d44155",
    "test_confirmation_index.tsv": "120391886d2b9b58beba1a901973d9ff488e1bc02dbb0dc143f1cc0dd0ca54f0",
}
ALLOWED_ROOT = Path(os.environ.get("PAUSING_PROJECT_ROOT", "/data/szhao_data/03_xijun"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_within(path: Path, root: Path) -> Path:
    resolved = path.resolve(strict=False)
    root_resolved = root.resolve(strict=True)
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise SystemExit(f"Refusing out-of-scope path: {resolved}")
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
    input_dir = ensure_within(args.input_dir, ALLOWED_ROOT)
    validation_dir = ensure_within(args.validation_dir, ALLOWED_ROOT)
    workdir = ensure_within(args.workdir, ALLOWED_ROOT)
    final_outdir = ensure_within(args.final_outdir, ALLOWED_ROOT)

    if input_dir.is_symlink() or validation_dir.is_symlink():
        raise SystemExit("Refusing symlink input or validation directory")
    validation_marker = validation_dir / "TFMODISCO_VALIDATION_DISCOVERY_COMPLETE"
    validation_parameters = validation_dir / "parameters.json"
    if validation_marker.read_text(encoding="utf-8").strip() != "PASS":
        raise SystemExit("Formal validation TF-MoDISco marker is not PASS")
    frozen_parameters = json.loads(validation_parameters.read_text(encoding="utf-8"))
    expected_frozen = {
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
    for key, expected in expected_frozen.items():
        if frozen_parameters.get(key) != expected:
            raise SystemExit(
                f"Validation parameter mismatch for {key}: {frozen_parameters.get(key)!r}"
            )

    if final_outdir.exists() or final_outdir.is_symlink():
        raise SystemExit(f"Final output already exists: {final_outdir}")
    if workdir.exists() or workdir.is_symlink():
        raise SystemExit(f"Work directory already exists: {workdir}")

    paths = {name: input_dir / name for name in EXPECTED_HASHES}
    for name, path in paths.items():
        if not path.is_file() or path.is_symlink():
            raise SystemExit(f"Missing, non-file, or symlink input: {path}")
        observed = sha256(path)
        if observed != EXPECTED_HASHES[name]:
            raise SystemExit(
                f"Input hash mismatch for {name}: expected {EXPECTED_HASHES[name]}, got {observed}"
            )

    workdir.mkdir(parents=False, exist_ok=False)
    one_hot_raw = np.load(paths["test_confirmation_one_hot.npy"])
    hypothetical_raw = np.load(paths["test_confirmation_hypothetical_contribs.npy"])
    index = pd.read_csv(paths["test_confirmation_index.tsv"], sep="\t")

    preflight = {
        "expected_shape": list(EXPECTED_SHAPE),
        "one_hot_shape": list(one_hot_raw.shape),
        "hypothetical_shape": list(hypothetical_raw.shape),
        "index_rows": int(len(index)),
        "one_hot_finite": bool(np.isfinite(one_hot_raw).all()),
        "hypothetical_finite": bool(np.isfinite(hypothetical_raw).all()),
        "one_hot_binary": bool(np.isin(one_hot_raw, [0.0, 1.0]).all()),
        "one_hot_channel_sum_one": bool(np.allclose(one_hot_raw.sum(axis=1), 1.0)),
        "unique_window_ids": bool(index["window_id"].is_unique),
        "all_positive": bool((index["y_binary"] == 1).all()),
        "input_order_seed_values": sorted(
            int(x) for x in index["input_order_seed"].unique().tolist()
        ),
        "input_sha256": EXPECTED_HASHES,
        "validation_parameters_sha256": sha256(validation_parameters),
    }
    status = (
        one_hot_raw.shape == EXPECTED_SHAPE
        and hypothetical_raw.shape == EXPECTED_SHAPE
        and len(index) == EXPECTED_N
        and all(
            preflight[key]
            for key in (
                "one_hot_finite",
                "hypothetical_finite",
                "one_hot_binary",
                "one_hot_channel_sum_one",
                "unique_window_ids",
                "all_positive",
            )
        )
        and preflight["input_order_seed_values"] == [42]
    )
    preflight["status"] = "pass" if status else "fail"
    (workdir / "preflight_qc.json").write_text(
        json.dumps(preflight, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(preflight, indent=2), flush=True)
    if not status:
        raise SystemExit("TF-MoDISco test input preflight failed")

    parameters = {
        "frozen_from": str(validation_parameters),
        "parameters_frozen_from_validation": True,
        "execution_interface": "modiscolite.tfmodisco.TFMoDISco",
        **expected_frozen,
    }
    (workdir / "parameters.json").write_text(
        json.dumps(parameters, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(parameters, indent=2), flush=True)

    random.seed(42)
    np.random.seed(42)
    one_hot = np.ascontiguousarray(one_hot_raw.transpose(0, 2, 1), dtype=np.float32)
    hypothetical = np.ascontiguousarray(
        hypothetical_raw.transpose(0, 2, 1), dtype=np.float32
    )

    positive_patterns, negative_patterns = modiscolite.tfmodisco.TFMoDISco(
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
    modiscolite.io.save_hdf5(
        str(output_h5), positive_patterns, negative_patterns, window_size=201
    )

    pattern_rows = []
    with h5py.File(output_h5, "r") as handle:
        top_level_keys = sorted(handle.keys())
        saved_window_size = int(handle.attrs["window_size"])
        for metacluster in ("pos_patterns", "neg_patterns"):
            if metacluster not in handle:
                continue
            pattern_names = sorted(
                (name for name in handle[metacluster] if name.startswith("pattern_")),
                key=lambda name: int(name.rsplit("_", 1)[1]),
            )
            for pattern_name in pattern_names:
                pattern = handle[metacluster][pattern_name]
                seqlets = pattern["seqlets"]
                starts = seqlets["start"][...].astype(int)
                ends = seqlets["end"][...].astype(int)
                example_indices = seqlets["example_idx"][...].astype(int)
                stored_n = int(np.ravel(seqlets["n_seqlets"][...])[0])
                midpoint_relative = (starts + ends) / 2.0 - 100.0
                checks_pass = bool(
                    stored_n == len(starts) == len(ends) == len(example_indices)
                    and np.all((starts >= 0) & (ends <= 201) & (ends > starts))
                    and np.all(
                        (example_indices >= 0) & (example_indices < len(index))
                    )
                    and np.isfinite(pattern["sequence"][...]).all()
                    and np.isfinite(pattern["contrib_scores"][...]).all()
                    and np.isfinite(pattern["hypothetical_contribs"][...]).all()
                )
                pattern_rows.append(
                    {
                        "metacluster": metacluster,
                        "pattern": pattern_name,
                        "n_seqlets": stored_n,
                        "median_seqlet_midpoint_relative_to_pause": float(
                            np.median(midpoint_relative)
                        ),
                        "fraction_midpoint_within_10bp": float(
                            np.mean(np.abs(midpoint_relative) <= 10)
                        ),
                        "unique_examples": int(np.unique(example_indices).size),
                        "checks_pass": checks_pass,
                    }
                )

    pattern_table = pd.DataFrame(pattern_rows)
    pattern_table.to_csv(workdir / "pattern_seqlet_qc.tsv", sep="\t", index=False)
    positive_count = int(
        (pattern_table["metacluster"] == "pos_patterns").sum()
    ) if len(pattern_table) else 0
    negative_count = int(
        (pattern_table["metacluster"] == "neg_patterns").sum()
    ) if len(pattern_table) else 0
    all_pattern_checks_pass = bool(
        positive_count > 0 and pattern_table["checks_pass"].all()
    )
    retained_positive_seqlets = int(
        pattern_table.loc[
            pattern_table["metacluster"] == "pos_patterns", "n_seqlets"
        ].sum()
    ) if len(pattern_table) else 0

    summary = {
        "status": "pass" if all_pattern_checks_pass else "fail",
        "species": "Bacillus subtilis 168",
        "role": "test_confirmation",
        "slurm_job_id": args.slurm_job_id,
        "modisco_version": importlib.metadata.version("modisco"),
        "test_examples": int(len(index)),
        "full_input_shape": list(one_hot.shape),
        "saved_window_size": saved_window_size,
        "input_order_seed": 42,
        "parameters_frozen_from_validation": True,
        "validation_parameters_sha256": sha256(validation_parameters),
        "top_level_keys": top_level_keys,
        "positive_patterns": positive_count,
        "negative_patterns": negative_count,
        "retained_positive_seqlets": retained_positive_seqlets,
        "all_pattern_qc_checks_pass": all_pattern_checks_pass,
        "output_h5": str(final_outdir / output_h5.name),
        "output_h5_bytes": int(output_h5.stat().st_size),
    }
    (workdir / "tfmodisco_run_qc.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    if summary["status"] != "pass":
        raise SystemExit("TF-MoDISco test pattern QC failed")

    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    (workdir / "environment_pip_freeze.txt").write_text(freeze, encoding="utf-8")

    output_hashes = {}
    for path in sorted(workdir.iterdir()):
        if path.is_file():
            output_hashes[path.name] = sha256(path)
    manifest = {
        "status": "pass",
        "species": "Bacillus subtilis 168",
        "role": "test_confirmation",
        "input_sha256": EXPECTED_HASHES,
        "validation_parameters_sha256": sha256(validation_parameters),
        "output_sha256_before_manifest_and_marker": output_hashes,
    }
    (workdir / "tfmodisco_output_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (workdir / "TFMODISCO_TEST_CONFIRMATION_COMPLETE").write_text(
        "PASS\n", encoding="utf-8"
    )
    os.replace(workdir, final_outdir)
    print("BSUB_TFMODISCO_TEST_CONFIRMATION_DONE", flush=True)
    print(f"output_dir\t{final_outdir}", flush=True)


if __name__ == "__main__":
    main()
