#!/usr/bin/env python
# Required Conda environment: tfmodisco
#SBATCH --job-name=mp_modisco
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-1%2
#SBATCH --output=workflow/13_figure3_micropause_interpretation/07_tfmodisco_results/00_logs/11_run_tfmodisco_%j.log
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

ROOT = Path(__file__).resolve().parents[2]

WORK = ROOT / "13_figure3_micropause_interpretation"

INPUT = WORK / "05_tfmodisco_inputs"

PILOT = WORK / "06_tfmodisco_qc"

OUTROOT = WORK / "07_tfmodisco_results"

PILOT_SCRIPT = WORK / "00_scripts/10_test_tfmodisco.py"

SPECIES = ["ecoli", "bsub"]

EXPECTED = {
    "ecoli": {
        "sequences": 28588,
        "positive": 7513,
        "negative": 2088
    },
    "bsub": {
        "sequences": 8268,
        "positive": 1943,
        "negative": 1519
    }
}

LENGTH = 101

RANDOM_SEED = 20261214

BASES = np.asarray(["A", "C", "G", "T"])

COORDINATES = np.r_[
    np.arange(-51, 0),
    np.arange(1, 51)
]


# ============================================================
# 2. Reuse validated pilot functions
# ============================================================

helpers = runpy.run_path(str(PILOT_SCRIPT))

sha256 = helpers["sha256"]

forward_only = helpers["forward_only"]

inspect_hdf5 = helpers["inspect_hdf5"]

PARAMETERS = dict(helpers["PARAMETERS"])


# ============================================================
# 3. Helpers
# ============================================================

def get_record(path, species):

    df = pd.read_csv(path, sep="\t")

    selected = df.loc[df["species"].eq(species)]

    assert len(selected) == 1, path

    return selected.iloc[0]


def save_table(df, path):

    tmp = path.with_name("." + path.name + ".tmp")

    df.to_csv(
        tmp,
        sep="\t",
        index=False,
        compression="gzip" if path.suffix == ".gz" else None
    )

    tmp.replace(path)


# ============================================================
# 4. Formal analysis
# ============================================================

def main():

    start_time = time.perf_counter()

    task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])

    species = SPECIES[task_id]

    expected = EXPECTED[species]

    out = OUTROOT / species

    out.mkdir(exist_ok=True)

    random.seed(RANDOM_SEED)

    np.random.seed(RANDOM_SEED)

    print("===== FORMAL TF-MoDISco =====")

    print("Species:", species)

    print("TF-MoDISco version:", version("modisco"))

    assert version("modisco") == "2.5.2"

    # --------------------------------------------------------
    # 4.1 Verify completed pilot and frozen parameters
    # --------------------------------------------------------

    pilot_qc = get_record(
        PILOT / "tfmodisco_pilot_qc.tsv",
        species
    )

    assert pilot_qc["status"] == "PASS"

    assert pilot_qc["revcomp_calls"] == 0

    assert pilot_qc["gkmer_calls"] > 0

    assert pilot_qc["get_2d_calls"] > 0

    pilot_h5 = (
        PILOT / species / "pilot_tfmodisco_results.h5"
    )

    assert sha256(pilot_h5) == pilot_qc["result_h5_sha256"]

    config = json.loads(
        (PILOT / "pilot_parameters.json").read_text()
    )

    assert config["orientation"] == "forward_only"

    assert config["random_seed"] == RANDOM_SEED

    assert config["parameters"] == PARAMETERS

    assert PARAMETERS["sliding_window_size"] == 20

    assert PARAMETERS["flank_size"] == 5

    assert PARAMETERS["target_seqlet_fdr"] == 0.05

    assert PARAMETERS[
        "max_seqlets_per_metacluster"
    ] == 20000

    source_manifest = pd.read_csv(
        PILOT / "modisco_source_manifest.tsv",
        sep="\t"
    )

    for row in source_manifest.itertuples(index=False):

        assert sha256(Path(row.path)) == row.sha256, row.path

    helper_hash = sha256(PILOT_SCRIPT)

    print("Pilot QC verification: PASS")

    print("Frozen parameters verification: PASS")

    print("Software source SHA256 verification: PASS")

    # --------------------------------------------------------
    # 4.2 Verify complete input and previous seqlet audit
    # --------------------------------------------------------

    input_qc = get_record(
        INPUT / "tfmodisco_input_qc.tsv",
        species
    )

    assert input_qc["status"] == "PASS"

    path = INPUT / f"{species}_tfmodisco_inputs.npz"

    input_hash = sha256(path)

    assert input_hash == input_qc["input_sha256"]

    assert input_hash == pilot_qc["source_input_sha256"]

    audit = pd.read_csv(
        PILOT / species / "seqlet_count_audit.tsv",
        sep="\t"
    )

    full = audit.loc[audit["scope"].eq("full_test")]

    assert len(full) == 1

    full = full.iloc[0]

    assert full["input_sequences"] == expected["sequences"]

    assert full[
        "positive_seqlets_before_cap"
    ] == expected["positive"]

    assert full[
        "negative_seqlets_before_cap"
    ] == expected["negative"]

    assert full["positive_seqlets_above_cap"] == 0

    assert full["negative_seqlets_above_cap"] == 0

    assert full["unassigned_seqlets"] == 0

    with np.load(path, allow_pickle=False) as data:

        onehot = data["onehot"]

        hypothetical = data["mean_hypothetical_contribs"]

        metadata = pd.DataFrame({
            "original_input_idx":
                np.arange(len(data["label"])),
            "pair_id": data["pair_id"],
            "label": data["label"],
            "sequence_101bp": data["sequence_101bp"]
        })

        np.testing.assert_array_equal(
            data["coordinates"], COORDINATES
        )

        np.testing.assert_array_equal(
            data["bases"], BASES
        )

        np.testing.assert_array_equal(
            data["seeds"], [1, 2, 3]
        )

    n = expected["sequences"]

    assert onehot.shape == (n, 4, LENGTH)

    assert hypothetical.shape == (n, 4, LENGTH)

    assert onehot.dtype == np.float32

    assert hypothetical.dtype == np.float32

    assert np.isfinite(hypothetical).all()

    assert np.isin(onehot, [0, 1]).all()

    assert (onehot.sum(axis=1) == 1).all()

    assert metadata["label"].value_counts().to_dict() == {
        0: n // 2,
        1: n // 2
    }

    assert not metadata.duplicated(
        ["pair_id", "label"]
    ).any()

    pair_qc = metadata.groupby("pair_id")[
        "label"
    ].agg(["size", "sum"])

    assert pair_qc["size"].eq(2).all()

    assert pair_qc["sum"].eq(1).all()

    # --------------------------------------------------------
    # 4.3 Preserve the exact full-test audit input order
    # --------------------------------------------------------

    order = np.random.default_rng(
        RANDOM_SEED
    ).permutation(n)

    assert len(np.unique(order)) == n

    # Convert N x 4 x 101 to N x 101 x 4.

    onehot = np.ascontiguousarray(
        onehot[order].transpose(0, 2, 1)
    )

    hypothetical = np.ascontiguousarray(
        hypothetical[order].transpose(0, 2, 1)
    )

    metadata = metadata.iloc[
        order
    ].reset_index(drop=True)

    metadata.insert(
        0, "example_idx", np.arange(n)
    )

    decoded = np.asarray([
        "".join(row)
        for row in BASES[onehot.argmax(axis=2)]
    ])

    np.testing.assert_array_equal(
        decoded,
        metadata["sequence_101bp"].to_numpy(dtype=str)
    )

    metadata_path = out / "input_sequences.tsv.gz"

    save_table(metadata, metadata_path)

    print("Formal input verification: PASS")

    print("Full input shape:", onehot.shape)

    print("Pause sequences:", n // 2)

    print("Nonpause sequences:", n // 2)

    print("No sequence subsampling.")

    print("Expected positive seqlets:", expected["positive"])

    print("Expected negative seqlets:", expected["negative"])

    # Record all actual parameters, including defaults.

    signature = inspect.signature(TFMoDISco)

    bound = signature.bind(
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

    (out / "formal_parameters.json").write_text(
        json.dumps({
            "species": species,
            "modisco_version": version("modisco"),
            "analysis": "full_test_mean_attributions",
            "orientation": "forward_only",
            "random_seed": RANDOM_SEED,
            "input_sequences": n,
            "input_length_bp": LENGTH,
            "input_sha256": input_hash,
            "pilot_script_sha256": helper_hash,
            "parameters": resolved
        }, indent=2) + "\n"
    )

    # --------------------------------------------------------
    # 4.4 Audit actual metacluster inputs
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

        print(
            f"Actual {name} metacluster input: {count}",
            flush=True
        )

        assert count == expected[name], (
            f"{name} seqlet count mismatch: "
            f"{count} != {expected[name]}"
        )

        assert not any(
            bool(s.is_revcomp)
            for s in seqlets
        )

        # Call the original clustering function unchanged.

        return original_cluster(*args, **kwargs)

    # --------------------------------------------------------
    # 4.5 Formal forward-only clustering
    # --------------------------------------------------------

    print("\n===== START FORMAL CLUSTERING =====")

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

    assert actual_counts == {
        "positive": expected["positive"],
        "negative": expected["negative"]
    }

    assert counters["gkmer_calls"] > 0

    assert counters[
        "gkmer_reverse_requests_redirected"
    ] > 0

    assert counters["get_2d_calls"] > 0

    assert counters["trackset_calls"] > 0

    assert counters["revcomp_calls"] == 0

    n_positive = len(pos_patterns or [])

    n_negative = len(neg_patterns or [])

    print("\nActual seqlet count verification: PASS")

    print("Positive patterns:", n_positive)

    print("Negative patterns:", n_negative)

    print("Orientation control:", counters)

    # --------------------------------------------------------
    # 4.6 Save and verify complete HDF5 output
    # --------------------------------------------------------

    result_h5 = out / "tfmodisco_results.h5"

    temp_h5 = out / ".tfmodisco_results.tmp.h5"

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

    if len(patterns) > 0:

        assert orientation_entries > 0

        assert patterns[
            "reverse_complement_seqlets"
        ].eq(0).all()

        assert patterns["n_seqlets"].ge(
            PARAMETERS["final_min_cluster_size"]
        ).all()

        assert patterns.loc[
            patterns["metacluster"].eq("positive"),
            "cwm_sum"
        ].gt(0).all()

        assert patterns.loc[
            patterns["metacluster"].eq("negative"),
            "cwm_sum"
        ].lt(0).all()

        assert (
            patterns["pause_seqlets"]
            + patterns["nonpause_seqlets"]
        ).eq(patterns["n_seqlets"]).all()

        patterns["pause_seqlet_pct"] = (
            100
            * patterns["pause_seqlets"]
            / patterns["n_seqlets"]
        )

    temp_h5.replace(result_h5)

    save_table(
        patterns,
        out / "pattern_summary.tsv"
    )

    save_table(
        seqlets,
        out / "seqlet_metadata.tsv.gz"
    )

    # --------------------------------------------------------
    # 4.7 Final integrity and summary
    # --------------------------------------------------------

    assert sha256(path) == input_hash

    assert sha256(PILOT_SCRIPT) == helper_hash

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

    status = (
        "PASS"
        if n_positive > 0 and n_negative > 0
        else "REVIEW"
    )

    summary = {
        "species": species,
        "test_sequences": n,
        "pause_sequences": n // 2,
        "nonpause_sequences": n // 2,
        "length_bp": LENGTH,
        "positive_candidate_seqlets":
            actual_counts["positive"],
        "negative_candidate_seqlets":
            actual_counts["negative"],
        "positive_patterns": n_positive,
        "negative_patterns": n_negative,
        "total_patterns": len(patterns),
        "positive_retained_seqlets": positive_retained,
        "negative_retained_seqlets": negative_retained,
        "total_retained_top_level_seqlets": len(seqlets),
        "unique_input_sequences_in_patterns":
            int(seqlets["example_idx"].nunique()),
        "orientation_entries_checked": orientation_entries,
        **counters,
        "runtime_minutes":
            (time.perf_counter() - start_time) / 60,
        "source_input_sha256": input_hash,
        "input_metadata_sha256": sha256(metadata_path),
        "pilot_script_sha256": helper_hash,
        "result_h5_sha256": sha256(result_h5),
        "status": status
    }

    save_table(
        pd.DataFrame([summary]),
        out / "tfmodisco_qc_summary.tsv"
    )

    print("\n===== FORMAL PATTERN SUMMARY =====")

    print(patterns.to_string(index=False))

    print("\n===== FINAL TF-MoDISco QC =====")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print("HDF5 sequence and contribution mapping: PASS")

    print("Original input unchanged: PASS")

    print("Installed software source unchanged: PASS")

    print("No model retraining performed.")

    print("No attribution recalculation performed.")

    print("No test sequence subsampling performed.")

    print("No candidate seqlet cap truncation performed.")

    if status == "PASS":

        print("FORMAL FORWARD-ONLY TF-MoDISco PASS")

    else:

        print("FORMAL TF-MoDISco REQUIRES REVIEW")


if __name__ == "__main__":

    main()
