#!/usr/bin/env python
# Required Conda environment: tfmodisco
#SBATCH --job-name=mp_pause_mod
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-1%2
#SBATCH --output=workflow/13_figure3_micropause_interpretation/09_tfmodisco_pause_only_results/00_logs/13_run_pause_only_tfmodisco_%j.log
#SBATCH --open-mode=truncate

import os
import sys

sys.dont_write_bytecode = True

THREADS = os.environ.get("SLURM_CPUS_PER_TASK", "8")

os.environ["OMP_NUM_THREADS"] = THREADS
os.environ["MKL_NUM_THREADS"] = THREADS
os.environ["OPENBLAS_NUM_THREADS"] = THREADS
os.environ["NUMBA_NUM_THREADS"] = THREADS

sys.stdout.reconfigure(line_buffering=True)

import inspect
import json
import random
import runpy
import time

from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd

from modiscolite import io
from modiscolite.tfmodisco import TFMoDISco


# ============================================================
# 1. Configuration
# ============================================================

ROOT = (Path(__file__).resolve().parents[2] / '13_figure3_micropause_interpretation')

INPUT = ROOT / "05_tfmodisco_inputs"

PILOT = ROOT / "06_tfmodisco_qc"

ALL_TEST = ROOT / "07_tfmodisco_results"

OUTROOT = ROOT / "09_tfmodisco_pause_only_results"

PILOT_SCRIPT = ROOT / "00_scripts/10_test_tfmodisco.py"

SPECIES = ["ecoli", "bsub"]

EXPECTED = {
    "ecoli": {
        "all_test": 28588,
        "pause_only": 14294
    },
    "bsub": {
        "all_test": 8268,
        "pause_only": 4134
    }
}

LENGTH = 101

RANDOM_SEED = 20261214

BASES = np.asarray(list("ACGT"))

COORDINATES = np.r_[-51:0, 1:51]


# ============================================================
# 2. Reuse validated functions
# ============================================================

helpers = runpy.run_path(str(PILOT_SCRIPT))

sha256 = helpers["sha256"]

forward_only = helpers["forward_only"]

audit_seqlets = helpers["audit_seqlets"]

inspect_hdf5 = helpers["inspect_hdf5"]

PARAMETERS = dict(helpers["PARAMETERS"])


# ============================================================
# 3. Helpers
# ============================================================

def save_table(df, path):

    tmp = path.with_name("." + path.name + ".tmp")

    df.to_csv(
        tmp,
        sep="\t",
        index=False,
        compression=(
            "gzip" if path.suffix == ".gz" else None
        )
    )

    tmp.replace(path)


def reset_random_seed():

    random.seed(RANDOM_SEED)

    np.random.seed(RANDOM_SEED)


# ============================================================
# 4. Main analysis
# ============================================================

def main():

    start_time = time.perf_counter()

    task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])

    species = SPECIES[task_id]

    expected = EXPECTED[species]

    out = OUTROOT / species

    out.mkdir(exist_ok=True)

    reset_random_seed()

    print("===== PAUSE-ONLY TF-MoDISco =====")

    print("Species:", species)

    print("TF-MoDISco version:", version("modisco"))

    assert version("modisco") == "2.5.2"

    # --------------------------------------------------------
    # 4.1 Verify previous All-test results and parameters
    # --------------------------------------------------------

    old_dir = ALL_TEST / species

    old_qc = pd.read_csv(
        old_dir / "tfmodisco_qc_summary.tsv",
        sep="\t"
    )

    assert len(old_qc) == 1

    old_qc = old_qc.iloc[0]

    assert old_qc["species"] == species

    assert old_qc["status"] == "PASS"

    assert old_qc["revcomp_calls"] == 0

    assert old_qc["test_sequences"] == expected["all_test"]

    assert old_qc["pause_sequences"] == expected["pause_only"]

    old_config_path = old_dir / "formal_parameters.json"

    old_config = json.loads(
        old_config_path.read_text()
    )

    assert old_config["analysis"] == "full_test_mean_attributions"

    assert old_config["orientation"] == "forward_only"

    assert old_config["random_seed"] == RANDOM_SEED

    assert old_config["input_length_bp"] == LENGTH

    input_path = (
        INPUT / f"{species}_tfmodisco_inputs.npz"
    )

    metadata_path = old_dir / "input_sequences.tsv.gz"

    old_h5_path = old_dir / "tfmodisco_results.h5"

    protected_hashes = {
        input_path: old_qc["source_input_sha256"],
        metadata_path: old_qc["input_metadata_sha256"],
        old_h5_path: old_qc["result_h5_sha256"],
        PILOT_SCRIPT: old_qc["pilot_script_sha256"]
    }

    for path, digest in protected_hashes.items():

        assert sha256(path) == digest, path

    pilot_config = json.loads(
        (PILOT / "pilot_parameters.json").read_text()
    )

    assert PARAMETERS == pilot_config["parameters"]

    assert pilot_config["orientation"] == "forward_only"

    assert pilot_config["random_seed"] == RANDOM_SEED

    source_manifest = pd.read_csv(
        PILOT / "modisco_source_manifest.tsv",
        sep="\t"
    )

    for row in source_manifest.itertuples(index=False):

        assert sha256(Path(row.path)) == row.sha256, row.path

    print("Previous All-test QC: PASS")

    print("Original input SHA256 verification: PASS")

    print("Software source SHA256 verification: PASS")

    # --------------------------------------------------------
    # 4.2 Select true Pause sequences only
    # --------------------------------------------------------

    full_metadata = pd.read_csv(
        metadata_path,
        sep="\t",
        dtype={"pair_id": str}
    )

    n_all = expected["all_test"]

    n = expected["pause_only"]

    assert len(full_metadata) == n_all

    np.testing.assert_array_equal(
        full_metadata["example_idx"],
        np.arange(n_all)
    )

    np.testing.assert_array_equal(
        np.sort(full_metadata["original_input_idx"]),
        np.arange(n_all)
    )

    assert full_metadata["label"].value_counts().to_dict() == {
        0: n,
        1: n
    }

    assert not full_metadata.duplicated(
        ["pair_id", "label"]
    ).any()

    # Retain exactly the original relative order
    # of Pause sequences in the All-test analysis.

    metadata = full_metadata.loc[
        full_metadata["label"].eq(1)
    ].copy().reset_index(drop=True)

    assert len(metadata) == n

    assert metadata["label"].eq(1).all()

    assert metadata["pair_id"].is_unique

    metadata = metadata.rename(
        columns={
            "example_idx": "all_test_example_idx"
        }
    )

    metadata.insert(
        0, "example_idx", np.arange(n)
    )

    order = metadata[
        "original_input_idx"
    ].to_numpy(dtype=int)

    assert len(np.unique(order)) == n

    with np.load(input_path, allow_pickle=False) as data:

        assert data["onehot"].shape == (n_all, 4, LENGTH)

        assert data["mean_hypothetical_contribs"].shape == (
            n_all, 4, LENGTH
        )

        np.testing.assert_array_equal(
            data["coordinates"], COORDINATES
        )

        np.testing.assert_array_equal(
            data["bases"], BASES
        )

        np.testing.assert_array_equal(
            data["seeds"], [1, 2, 3]
        )

        np.testing.assert_array_equal(
            data["label"][order],
            metadata["label"].to_numpy()
        )

        np.testing.assert_array_equal(
            data["pair_id"][order],
            metadata["pair_id"].to_numpy(dtype=str)
        )

        np.testing.assert_array_equal(
            data["sequence_101bp"][order],
            metadata["sequence_101bp"].to_numpy(dtype=str)
        )

        onehot = np.ascontiguousarray(
            data["onehot"][order].transpose(0, 2, 1)
        )

        hypothetical = np.ascontiguousarray(
            data["mean_hypothetical_contribs"][
                order
            ].transpose(0, 2, 1)
        )

    assert onehot.shape == (n, LENGTH, 4)

    assert hypothetical.shape == (n, LENGTH, 4)

    assert onehot.dtype == np.float32

    assert hypothetical.dtype == np.float32

    assert np.isfinite(hypothetical).all()

    assert np.isin(onehot, [0, 1]).all()

    assert (onehot.sum(axis=2) == 1).all()

    decoded = np.asarray([
        "".join(row)
        for row in BASES[onehot.argmax(axis=2)]
    ])

    np.testing.assert_array_equal(
        decoded,
        metadata["sequence_101bp"].to_numpy(dtype=str)
    )

    new_metadata_path = (
        out / "pause_only_input_sequences.tsv.gz"
    )

    save_table(metadata, new_metadata_path)

    print("\n===== PAUSE-ONLY INPUT =====")

    print("Original All-test sequences:", n_all)

    print("Selected Pause sequences:", n)

    print("Selected Nonpause sequences:", 0)

    print("Input shape:", onehot.shape)

    print("Original relative input order preserved: PASS")

    print("Sequence and attribution mapping: PASS")

    # --------------------------------------------------------
    # 4.3 Verify all parameters against All-test
    # --------------------------------------------------------

    bound = inspect.signature(TFMoDISco).bind(
        one_hot=onehot,
        hypothetical_contribs=hypothetical,
        **PARAMETERS
    )

    bound.apply_defaults()

    resolved = {
        key: value
        for key, value in bound.arguments.items()
        if key not in [
            "one_hot",
            "hypothetical_contribs"
        ]
    }

    # Normalize tuples to JSON lists before comparison.

    resolved_json = json.loads(
        json.dumps(resolved)
    )

    assert resolved_json == old_config["parameters"]

    config = {
        "species": species,
        "analysis": "pause_only_mean_attributions",
        "comparison_analysis": "full_test_mean_attributions",
        "input_label": 1,
        "input_sequences": n,
        "input_length_bp": LENGTH,
        "orientation": "forward_only",
        "random_seed": RANDOM_SEED,
        "modisco_version": version("modisco"),
        "input_order": "preserved_from_all_test",
        "source_input_sha256": sha256(input_path),
        "all_test_h5_sha256": sha256(old_h5_path),
        "all_test_parameters_sha256": sha256(old_config_path),
        "pilot_script_sha256": sha256(PILOT_SCRIPT),
        "parameters": resolved_json
    }

    (out / "pause_only_parameters.json").write_text(
        json.dumps(config, indent=2) + "\n"
    )

    print("All clustering parameters unchanged: PASS")

    # --------------------------------------------------------
    # 4.4 Audit Pause-only candidate seqlets
    # --------------------------------------------------------

    reset_random_seed()

    audit = audit_seqlets(
        onehot,
        hypothetical
    )

    save_table(
        pd.DataFrame([{
            "species": species,
            "scope": "pause_only",
            **audit
        }]),
        out / "pause_only_seqlet_count_audit.tsv"
    )

    print("\n===== PAUSE-ONLY SEQLET AUDIT =====")

    for key, value in audit.items():

        print(f"{key}: {value}")

    candidates = {
        "positive": int(
            audit["positive_seqlets_before_cap"]
        ),
        "negative": int(
            audit["negative_seqlets_before_cap"]
        )
    }

    minimum = PARAMETERS["min_metacluster_size"]

    cap = PARAMETERS["max_seqlets_per_metacluster"]

    # TF-MoDISco 2.5.2 runs clustering only if
    # the number of seqlets is greater than
    # min_metacluster_size.

    expected_actual = {
        sign: min(count, cap)
        for sign, count in candidates.items()
        if count > minimum
    }

    cap_truncated = any(
        count > cap
        for count in candidates.values()
    )

    print("Expected metacluster inputs:", expected_actual)

    # --------------------------------------------------------
    # 4.5 Audit actual metacluster input counts
    # --------------------------------------------------------

    tfmodule = inspect.getmodule(TFMoDISco)

    original_cluster = tfmodule.seqlets_to_patterns

    cluster_signature = inspect.signature(
        original_cluster
    )

    actual_counts = {}

    def audited_clustering(*args, **kwargs):

        bound_cluster = cluster_signature.bind(
            *args, **kwargs
        )

        sign = int(
            bound_cluster.arguments["track_signs"]
        )

        assert sign in [1, -1]

        name = "positive" if sign == 1 else "negative"

        seqlets = bound_cluster.arguments["seqlets"]

        count = len(seqlets)

        assert name not in actual_counts

        actual_counts[name] = count

        assert name in expected_actual

        assert count == expected_actual[name], (
            f"{name}: actual={count}, "
            f"expected={expected_actual[name]}"
        )

        assert not any(
            bool(s.is_revcomp)
            for s in seqlets
        )

        print(
            f"Actual {name} metacluster input: {count}",
            flush=True
        )

        return original_cluster(*args, **kwargs)

    # --------------------------------------------------------
    # 4.6 Run Pause-only TF-MoDISco
    # --------------------------------------------------------

    print("\n===== START PAUSE-ONLY CLUSTERING =====")

    reset_random_seed()

    tfmodule.seqlets_to_patterns = audited_clustering

    try:

        with forward_only() as counters:

            pos_patterns, neg_patterns = TFMoDISco(
                one_hot=onehot,
                hypothetical_contribs=hypothetical,
                **PARAMETERS
            )

    finally:

        tfmodule.seqlets_to_patterns = original_cluster

    assert actual_counts == expected_actual

    assert counters["revcomp_calls"] == 0

    assert counters["trackset_calls"] > 0

    # Empty metaclusters are legitimate outputs.

    if pos_patterns is None:

        pos_patterns = []

    if neg_patterns is None:

        neg_patterns = []

    n_positive = len(pos_patterns)

    n_negative = len(neg_patterns)

    if expected_actual:

        assert counters["gkmer_calls"] > 0

        assert counters[
            "gkmer_reverse_requests_redirected"
        ] > 0

        assert counters["get_2d_calls"] > 0

    print("\nActual seqlet count verification: PASS")

    print("Positive patterns:", n_positive)

    print("Negative patterns:", n_negative)

    print("Orientation counters:", counters)

    # --------------------------------------------------------
    # 4.7 Save and validate Pause-only HDF5
    # --------------------------------------------------------

    result_h5 = out / "pause_only_tfmodisco_results.h5"

    temp_h5 = out / ".pause_only_tfmodisco_results.tmp.h5"

    io.save_hdf5(
        str(temp_h5),
        pos_patterns,
        neg_patterns,
        LENGTH
    )

    patterns, seqlets, orientation_entries = inspect_hdf5(
        temp_h5,
        onehot,
        hypothetical,
        metadata
    )

    assert len(patterns) == n_positive + n_negative

    if len(patterns):

        assert orientation_entries > 0

        assert patterns["n_seqlets"].ge(
            PARAMETERS["final_min_cluster_size"]
        ).all()

        assert patterns["nonpause_seqlets"].eq(0).all()

        assert patterns[
            "reverse_complement_seqlets"
        ].eq(0).all()

        assert patterns["pause_seqlets"].eq(
            patterns["n_seqlets"]
        ).all()

        assert patterns.loc[
            patterns["metacluster"].eq("positive"),
            "cwm_sum"
        ].gt(0).all()

        assert patterns.loc[
            patterns["metacluster"].eq("negative"),
            "cwm_sum"
        ].lt(0).all()

        assert seqlets["label"].eq(1).all()

    patterns.insert(0, "species", species)

    patterns.insert(1, "analysis", "pause_only")

    seqlets.insert(0, "species", species)

    seqlets.insert(1, "analysis", "pause_only")

    seqlets["all_test_example_idx"] = (
        metadata["all_test_example_idx"].to_numpy()[
            seqlets["example_idx"].to_numpy(dtype=int)
        ]
    )

    temp_h5.replace(result_h5)

    save_table(
        patterns,
        out / "pause_only_pattern_summary.tsv"
    )

    save_table(
        seqlets,
        out / "pause_only_seqlet_metadata.tsv.gz"
    )

    # --------------------------------------------------------
    # 4.8 Final QC and preservation of old results
    # --------------------------------------------------------

    for path, digest in protected_hashes.items():

        assert sha256(path) == digest, path

    for row in source_manifest.itertuples(index=False):

        assert sha256(Path(row.path)) == row.sha256

    positive_retained = int(
        patterns.loc[
            patterns["metacluster"].eq("positive"),
            "n_seqlets"
        ].sum()
    )

    negative_retained = int(
        patterns.loc[
            patterns["metacluster"].eq("negative"),
            "n_seqlets"
        ].sum()
    )

    assert len(seqlets) == (
        positive_retained + negative_retained
    )

    # Zero negative patterns is NOT an error.
    # Require positive patterns for the planned
    # pause-related motif discovery analysis.

    status = (
        "PASS"
        if n_positive > 0 and not cap_truncated
        else "REVIEW"
    )

    summary = {
        "species": species,
        "analysis": "pause_only",
        "original_all_test_sequences": n_all,
        "input_sequences": n,
        "pause_sequences": n,
        "nonpause_sequences": 0,
        "length_bp": LENGTH,
        "positive_candidate_seqlets":
            candidates["positive"],
        "negative_candidate_seqlets":
            candidates["negative"],
        "unassigned_seqlets":
            audit["unassigned_seqlets"],
        "sign_threshold":
            audit["sign_threshold"],
        "positive_cluster_input":
            actual_counts.get("positive", 0),
        "negative_cluster_input":
            actual_counts.get("negative", 0),
        "positive_patterns": n_positive,
        "negative_patterns": n_negative,
        "total_patterns": len(patterns),
        "positive_retained_seqlets": positive_retained,
        "negative_retained_seqlets": negative_retained,
        "total_retained_top_level_seqlets": len(seqlets),
        "unique_input_sequences_in_patterns":
            int(seqlets["example_idx"].nunique()),
        "orientation_entries_checked": orientation_entries,
        "candidate_cap_truncated": cap_truncated,
        **counters,
        "runtime_minutes":
            (time.perf_counter() - start_time) / 60,
        "source_input_sha256": sha256(input_path),
        "all_test_h5_sha256": sha256(old_h5_path),
        "input_metadata_sha256":
            sha256(new_metadata_path),
        "result_h5_sha256": sha256(result_h5),
        "status": status
    }

    save_table(
        pd.DataFrame([summary]),
        out / "pause_only_tfmodisco_qc_summary.tsv"
    )

    print("\n===== PAUSE-ONLY PATTERN SUMMARY =====")

    print(patterns.to_string(index=False))

    print("\n===== FINAL PAUSE-ONLY QC =====")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print("HDF5 sequence and contribution mapping: PASS")

    print("Original attribution input unchanged: PASS")

    print("Original All-test HDF5 unchanged: PASS")

    print("Installed software source unchanged: PASS")

    print("No model retraining performed.")

    print("No attribution recalculation performed.")

    print("No Pause sequence subsampling performed.")

    if status == "PASS":

        print("PAUSE-ONLY TF-MoDISco PASS")

    else:

        print("PAUSE-ONLY TF-MoDISco REQUIRES REVIEW")


if __name__ == "__main__":

    main()
