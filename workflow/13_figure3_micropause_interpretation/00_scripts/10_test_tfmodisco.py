#!/usr/bin/env python
# Required Conda environment: tfmodisco
#SBATCH --job-name=mp_mod_qc
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=workflow/13_figure3_micropause_interpretation/06_tfmodisco_qc/00_logs/10_test_tfmodisco_%j.log
#SBATCH --open-mode=truncate

import os
import sys

sys.dont_write_bytecode = True

THREADS = os.environ.get("SLURM_CPUS_PER_TASK", "8")

os.environ["OMP_NUM_THREADS"] = THREADS
os.environ["MKL_NUM_THREADS"] = THREADS
os.environ["OPENBLAS_NUM_THREADS"] = THREADS
os.environ["NUMBA_NUM_THREADS"] = THREADS

import hashlib
import inspect
import json
import random
import time

from pathlib import Path
from contextlib import contextmanager
from importlib.metadata import version

import numpy as np
import pandas as pd
import h5py

from modiscolite import core
from modiscolite import util
from modiscolite import io
from modiscolite import affinitymat
from modiscolite import aggregator
from modiscolite import gapped_kmer
from modiscolite import extract_seqlets

from modiscolite.tfmodisco import TFMoDISco


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

WORK = ROOT / "13_figure3_micropause_interpretation"

INPUT = WORK / "05_tfmodisco_inputs"

OUT = WORK / "06_tfmodisco_qc"

SPECIES = ["ecoli", "bsub"]

TEST_COUNTS = {
    "ecoli": 28588,
    "bsub": 8268
}

LENGTH = 101

N_PAIRS = 1000

RANDOM_SEED = 20261214

BASES = np.asarray(["A", "C", "G", "T"])

COORDINATES = np.r_[
    np.arange(-51, 0),
    np.arange(1, 51)
]

PARAMETERS = {
    "sliding_window_size": 20,
    "flank_size": 5,
    "target_seqlet_fdr": 0.05,
    "min_metacluster_size": 100,
    "max_seqlets_per_metacluster": 20000,
    "weak_threshold_for_counting_sign": 0.8,
    "min_passing_windows_frac": 0.03,
    "max_passing_windows_frac": 0.20,
    "n_leiden_runs": 50,
    "n_leiden_iterations": -1,
    "min_overlap_while_sliding": 0.7,
    "nearest_neighbors_to_compute": 500,
    "affmat_correlation_threshold": 0.15,
    "tsne_perplexity": 10.0,
    "frac_support_to_trim_to": 0.2,
    "min_num_to_trim_to": 30,
    "trim_to_window_size": 30,
    "initial_flank_to_add": 10,
    "final_flank_to_add": 0,
    "subcluster_perplexity": 50,
    "merging_max_seqlets_subsample": 1000,
    "final_min_cluster_size": 20,
    "min_ic_in_window": 0.6,
    "min_ic_windowsize": 6,
    "ppm_pseudocount": 0.001,
    "verbose": True
}


# ============================================================
# 2. Helpers
# ============================================================

def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def verify_environment():

    assert version("modisco") == "2.5.2"

    signature = inspect.signature(TFMoDISco)

    for name in PARAMETERS:

        assert name in signature.parameters, name

    assert "take_fwd" in inspect.signature(
        gapped_kmer._seqlet_to_gkmers
    ).parameters

    assert hasattr(core.Seqlet, "revcomp")

    print("Software version:", version("modisco"))

    print("TFMoDISco signature:", signature)

    # Record installed source code identity.

    rows = []

    for module in [
        core,
        util,
        affinitymat,
        aggregator,
        gapped_kmer,
        extract_seqlets,
        io,
        inspect.getmodule(TFMoDISco)
    ]:

        path = Path(module.__file__)

        rows.append({
            "module": module.__name__,
            "path": str(path),
            "sha256": sha256(path)
        })

    pd.DataFrame(rows).to_csv(
        OUT / "modisco_source_manifest.tsv",
        sep="\t",
        index=False
    )

    print("Environment QC: PASS")


# ============================================================
# 3. Forward-only implementation
# ============================================================

@contextmanager
def forward_only():

    original_gkmers = gapped_kmer._seqlet_to_gkmers

    original_get_2d = util.get_2d_data_from_patterns

    original_revcomp = core.Seqlet.revcomp

    original_create_seqlets = core.TrackSet.create_seqlets

    gkmer_signature = inspect.signature(original_gkmers)

    counters = {
        "gkmer_calls": 0,
        "gkmer_reverse_requests_redirected": 0,
        "get_2d_calls": 0,
        "revcomp_calls": 0,
        "trackset_calls": 0
    }

    def forward_gkmers(*args, **kwargs):

        bound = gkmer_signature.bind(*args, **kwargs)

        counters["gkmer_calls"] += 1

        if not bound.arguments["take_fwd"]:

            counters[
                "gkmer_reverse_requests_redirected"
            ] += 1

        # Use the forward representation in both
        # coarse-similarity branches.

        bound.arguments["take_fwd"] = True

        return original_gkmers(
            *bound.args,
            **bound.kwargs
        )

    def forward_get_2d(*args, **kwargs):

        counters["get_2d_calls"] += 1

        fwd, _ = original_get_2d(*args, **kwargs)

        # Both similarity branches now receive
        # identical forward-oriented data.

        return fwd, fwd.copy()

    def forbidden_revcomp(self):

        counters["revcomp_calls"] += 1

        raise RuntimeError(
            "FORWARD-ONLY QC FAILED: "
            "Seqlet.revcomp() was called."
        )

    def guarded_create_seqlets(self, seqlets):

        counters["trackset_calls"] += 1

        assert not any(
            bool(s.is_revcomp)
            for s in seqlets
        ), "Reverse-oriented seqlet detected"

        return original_create_seqlets(
            self,
            seqlets
        )

    gapped_kmer._seqlet_to_gkmers = forward_gkmers

    util.get_2d_data_from_patterns = forward_get_2d

    core.Seqlet.revcomp = forbidden_revcomp

    core.TrackSet.create_seqlets = guarded_create_seqlets

    try:

        yield counters

    finally:

        gapped_kmer._seqlet_to_gkmers = original_gkmers

        util.get_2d_data_from_patterns = original_get_2d

        core.Seqlet.revcomp = original_revcomp

        core.TrackSet.create_seqlets = original_create_seqlets


# ============================================================
# 4. Count seqlets before clustering and truncation
# ============================================================

def audit_seqlets(onehot, hypothetical):

    observed = onehot * hypothetical

    scores = observed.sum(axis=2)

    window = PARAMETERS["sliding_window_size"]

    flank = PARAMETERS["flank_size"]

    seqlets, threshold = extract_seqlets.extract_seqlets(
        attribution_scores=scores,
        window_size=window,
        flank=flank,
        suppress=int(0.5 * window) + flank,
        target_fdr=PARAMETERS["target_seqlet_fdr"],
        min_passing_windows_frac=
            PARAMETERS["min_passing_windows_frac"],
        max_passing_windows_frac=
            PARAMETERS["max_passing_windows_frac"],
        weak_threshold_for_counting_sign=
            PARAMETERS["weak_threshold_for_counting_sign"]
    )

    positive = 0

    negative = 0

    unassigned = 0

    for s in seqlets:

        assert not s.is_revcomp

        assert 0 <= s.example_idx < len(onehot)

        assert 0 <= s.start < s.end <= LENGTH

        assert s.end - s.start == window + 2 * flank

        # Match the metacluster assignment logic
        # used by TFMoDISco 2.5.2.

        score = np.sum(
            observed[
                s.example_idx,
                s.start + flank:s.end - flank,
                :
            ]
        )

        if score > threshold:

            positive += 1

        elif score < -threshold:

            negative += 1

        else:

            unassigned += 1

    assert positive + negative + unassigned == len(seqlets)

    cap = PARAMETERS["max_seqlets_per_metacluster"]

    return {
        "input_sequences": len(onehot),
        "extracted_seqlets": len(seqlets),
        "positive_seqlets_before_cap": positive,
        "negative_seqlets_before_cap": negative,
        "unassigned_seqlets": unassigned,
        "positive_seqlets_above_cap": max(positive - cap, 0),
        "negative_seqlets_above_cap": max(negative - cap, 0),
        "sign_threshold": float(threshold)
    }


# ============================================================
# 5. Verify saved HDF5 against the actual input matrices
# ============================================================

def inspect_hdf5(path, onehot, hypothetical, metadata):

    rows = []

    seqlet_rows = []

    orientation_entries = 0

    with h5py.File(path, "r") as h:

        assert int(h.attrs["window_size"]) == LENGTH

        def verify_seqlet_group(name, obj):

            nonlocal orientation_entries

            if not isinstance(obj, h5py.Group):

                return

            if name.split("/")[-1] != "seqlets":

                return

            example_idx = obj["example_idx"][:]

            starts = obj["start"][:]

            ends = obj["end"][:]

            orientations = obj["is_revcomp"][:]

            sequences = obj["sequence"][:]

            contributions = obj["contrib_scores"][:]

            hypotheses = obj["hypothetical_contribs"][:]

            n = len(example_idx)

            assert n == int(obj["n_seqlets"][0])

            assert len(starts) == len(ends) == n

            assert len(orientations) == n

            assert not orientations.any()

            assert len(sequences) == n

            assert len(contributions) == n

            assert len(hypotheses) == n

            orientation_entries += n

            for k, (idx, start, end) in enumerate(
                zip(example_idx, starts, ends)
            ):

                idx = int(idx)
                start = int(start)
                end = int(end)

                assert 0 <= idx < len(onehot)

                assert 0 <= start < end <= LENGTH

                np.testing.assert_array_equal(
                    sequences[k],
                    onehot[idx, start:end, :]
                )

                np.testing.assert_array_equal(
                    hypotheses[k],
                    hypothetical[idx, start:end, :]
                )

                np.testing.assert_array_equal(
                    contributions[k],
                    onehot[idx, start:end, :]
                    * hypothetical[idx, start:end, :]
                )

        # Check both top-level patterns and subpatterns.

        h.visititems(verify_seqlet_group)

        for sign, group_name in [
            ("positive", "pos_patterns"),
            ("negative", "neg_patterns")
        ]:

            if group_name not in h:

                continue

            for name, pattern in h[group_name].items():

                cwm = pattern["contrib_scores"][:]

                ppm = pattern["sequence"][:]

                hcwm = pattern["hypothetical_contribs"][:]

                assert cwm.ndim == 2

                assert cwm.shape[1] == 4

                assert ppm.shape == hcwm.shape == cwm.shape

                assert np.isfinite(cwm).all()

                assert np.isfinite(ppm).all()

                assert np.isfinite(hcwm).all()

                seqlets = pattern["seqlets"]

                idxs = seqlets["example_idx"][:]

                starts = seqlets["start"][:]

                ends = seqlets["end"][:]

                labels = metadata.iloc[idxs]["label"].to_numpy()

                rows.append({
                    "metacluster": sign,
                    "pattern": name,
                    "pattern_length_bp": len(cwm),
                    "n_seqlets": len(idxs),
                    "n_unique_input_sequences":
                        len(np.unique(idxs)),
                    "pause_seqlets": int((labels == 1).sum()),
                    "nonpause_seqlets": int((labels == 0).sum()),
                    "reverse_complement_seqlets": 0,
                    "cwm_sum": float(cwm.sum())
                })

                for idx, start, end in zip(
                    idxs, starts, ends
                ):

                    idx = int(idx)
                    start = int(start)
                    end = int(end)

                    row = metadata.iloc[idx]

                    seqlet_rows.append({
                        "metacluster": sign,
                        "pattern": name,
                        "example_idx": idx,
                        "original_input_idx":
                            int(row["original_input_idx"]),
                        "pair_id": row["pair_id"],
                        "label": int(row["label"]),
                        "start_index_0based": start,
                        "end_index_exclusive": end,
                        "start_pause_coordinate":
                            int(COORDINATES[start]),
                        "end_pause_coordinate":
                            int(COORDINATES[end - 1]),
                        "is_revcomp": False
                    })

    pattern_columns = [
        "metacluster",
        "pattern",
        "pattern_length_bp",
        "n_seqlets",
        "n_unique_input_sequences",
        "pause_seqlets",
        "nonpause_seqlets",
        "reverse_complement_seqlets",
        "cwm_sum"
    ]

    seqlet_columns = [
        "metacluster",
        "pattern",
        "example_idx",
        "original_input_idx",
        "pair_id",
        "label",
        "start_index_0based",
        "end_index_exclusive",
        "start_pause_coordinate",
        "end_pause_coordinate",
        "is_revcomp"
    ]

    return (
        pd.DataFrame(rows, columns=pattern_columns),
        pd.DataFrame(seqlet_rows, columns=seqlet_columns),
        orientation_entries
    )


# ============================================================
# 6. Run one species
# ============================================================

def run_species(species, qc):

    start_time = time.perf_counter()

    random.seed(RANDOM_SEED)

    np.random.seed(RANDOM_SEED)

    print("\n" + "=" * 70)

    print("Species:", species)

    out = OUT / species

    out.mkdir(exist_ok=True)

    record = qc.loc[qc["species"].eq(species)]

    assert len(record) == 1

    record = record.iloc[0]

    assert record["status"] == "PASS"

    path = INPUT / f"{species}_tfmodisco_inputs.npz"

    input_hash = sha256(path)

    assert input_hash == record["input_sha256"]

    with np.load(path, allow_pickle=False) as data:

        onehot = data["onehot"]

        hypothetical = data["mean_hypothetical_contribs"]

        pair_ids = data["pair_id"]

        labels = data["label"]

        sequences = data["sequence_101bp"]

        np.testing.assert_array_equal(
            data["coordinates"], COORDINATES
        )

        np.testing.assert_array_equal(
            data["bases"], BASES
        )

        np.testing.assert_array_equal(
            data["seeds"], [1, 2, 3]
        )

    n = TEST_COUNTS[species]

    assert onehot.shape == (n, 4, LENGTH)

    assert hypothetical.shape == (n, 4, LENGTH)

    assert onehot.dtype == np.float32

    assert hypothetical.dtype == np.float32

    assert np.isfinite(hypothetical).all()

    assert np.isin(onehot, [0, 1]).all()

    assert (onehot.sum(axis=1) == 1).all()

    # Convert to the TF-MoDISco Python API convention:
    # N x L x 4.

    onehot = np.ascontiguousarray(
        onehot.transpose(0, 2, 1)
    )

    hypothetical = np.ascontiguousarray(
        hypothetical.transpose(0, 2, 1)
    )

    metadata = pd.DataFrame({
        "original_input_idx": np.arange(n),
        "pair_id": pair_ids,
        "label": labels,
        "sequence_101bp": sequences
    })

    assert not metadata.duplicated(
        ["pair_id", "label"]
    ).any()

    pair_qc = metadata.groupby("pair_id")[
        "label"
    ].agg(["size", "sum"])

    assert pair_qc["size"].eq(2).all()

    assert pair_qc["sum"].eq(1).all()

    print("Formal input verification: PASS")

    print("Full input shape:", onehot.shape)

    # --------------------------------------------------------
    # 6.1 Audit full-input seqlet numbers only
    # --------------------------------------------------------

    order = np.random.default_rng(
        RANDOM_SEED
    ).permutation(n)

    full_audit = audit_seqlets(
        onehot[order],
        hypothetical[order]
    )

    print("\n===== Full-input seqlet audit =====")

    for key, value in full_audit.items():

        print(f"{key}: {value}")

    # --------------------------------------------------------
    # 6.2 Select 1000 complete matched pairs
    # --------------------------------------------------------

    unique_ids = sorted(metadata["pair_id"].unique())

    sampled_ids = random.Random(
        RANDOM_SEED
    ).sample(unique_ids, N_PAIRS)

    idx = np.flatnonzero(
        metadata["pair_id"].isin(sampled_ids).to_numpy()
    )

    idx = np.random.default_rng(
        RANDOM_SEED
    ).permutation(idx)

    pilot_meta = metadata.iloc[idx].reset_index(drop=True)

    pilot_onehot = np.ascontiguousarray(onehot[idx])

    pilot_hypothetical = np.ascontiguousarray(
        hypothetical[idx]
    )

    assert len(pilot_meta) == 2000

    assert pilot_meta["label"].value_counts().to_dict() == {
        0: 1000,
        1: 1000
    }

    pilot_meta.insert(
        0, "example_idx", np.arange(len(pilot_meta))
    )

    pilot_meta.to_csv(
        out / "pilot_input_sequences.tsv.gz",
        sep="\t",
        index=False
    )

    print("\n===== Pilot input =====")

    print("Pilot sequences:", len(pilot_meta))

    print("Pause: 1000")

    print("Nonpause: 1000")

    print("Pilot matrix shape:", pilot_onehot.shape)

    pilot_audit = audit_seqlets(
        pilot_onehot,
        pilot_hypothetical
    )

    audit_table = pd.DataFrame([
        {"scope": "full_test", **full_audit},
        {"scope": "pilot", **pilot_audit}
    ])

    audit_table.to_csv(
        out / "seqlet_count_audit.tsv",
        sep="\t",
        index=False
    )

    print(audit_table.to_string(index=False))

    # --------------------------------------------------------
    # 6.3 Pilot forward-only clustering
    # --------------------------------------------------------

    print("\n===== Forward-only TF-MoDISco pilot =====")

    with forward_only() as counters:

        pos_patterns, neg_patterns = TFMoDISco(
            one_hot=pilot_onehot,
            hypothetical_contribs=pilot_hypothetical,
            **PARAMETERS
        )

    assert counters["revcomp_calls"] == 0

    assert counters["trackset_calls"] > 0

    n_positive = len(pos_patterns or [])

    n_negative = len(neg_patterns or [])

    print("\n===== Orientation control counters =====")

    for key, value in counters.items():

        print(f"{key}: {value}")

    print("Positive patterns:", n_positive)

    print("Negative patterns:", n_negative)

    clustering_exercised = (
        counters["gkmer_calls"] > 0
        and counters["gkmer_reverse_requests_redirected"] > 0
        and counters["get_2d_calls"] > 0
    )

    # --------------------------------------------------------
    # 6.4 Save and independently verify HDF5
    # --------------------------------------------------------

    result_h5 = out / "pilot_tfmodisco_results.h5"

    temp_h5 = out / ".pilot_tfmodisco_results.tmp.h5"

    io.save_hdf5(
        str(temp_h5),
        pos_patterns,
        neg_patterns,
        LENGTH
    )

    patterns, seqlets, orientation_entries = inspect_hdf5(
        temp_h5,
        pilot_onehot,
        pilot_hypothetical,
        pilot_meta
    )

    assert len(patterns) == n_positive + n_negative

    if len(patterns) > 0:

        assert orientation_entries > 0

    temp_h5.replace(result_h5)

    patterns.to_csv(
        out / "pilot_pattern_summary.tsv",
        sep="\t",
        index=False
    )

    seqlets.to_csv(
        out / "pilot_seqlet_metadata.tsv.gz",
        sep="\t",
        index=False
    )

    assert sha256(path) == input_hash

    status = (
        "PASS"
        if clustering_exercised and len(patterns) > 0
        else "REVIEW"
    )

    summary = {
        "species": species,
        "full_test_sequences": n,
        "pilot_sequences": len(pilot_meta),
        "full_positive_seqlets":
            full_audit["positive_seqlets_before_cap"],
        "full_negative_seqlets":
            full_audit["negative_seqlets_before_cap"],
        "full_positive_above_cap":
            full_audit["positive_seqlets_above_cap"],
        "full_negative_above_cap":
            full_audit["negative_seqlets_above_cap"],
        "pilot_positive_seqlets":
            pilot_audit["positive_seqlets_before_cap"],
        "pilot_negative_seqlets":
            pilot_audit["negative_seqlets_before_cap"],
        "positive_patterns": n_positive,
        "negative_patterns": n_negative,
        "retained_top_level_seqlets": len(seqlets),
        "orientation_entries_checked": orientation_entries,
        **counters,
        "runtime_minutes":
            (time.perf_counter() - start_time) / 60,
        "source_input_sha256": input_hash,
        "result_h5_sha256": sha256(result_h5),
        "status": status
    }

    print("\n===== Pilot pattern summary =====")

    print(patterns.to_string(index=False))

    print("\n===== Final pilot QC =====")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print("HDF5 sequence and contribution mapping: PASS")

    print("Original input unchanged: PASS")

    return summary


# ============================================================
# 7. Main
# ============================================================

def main():

    print("===== TF-MoDISco forward-only pilot =====")

    verify_environment()

    qc = pd.read_csv(
        INPUT / "tfmodisco_input_qc.tsv",
        sep="\t"
    )

    assert len(qc) == 2

    assert qc["status"].eq("PASS").all()

    configuration = {
        "analysis": "technical_pilot",
        "orientation": "forward_only",
        "random_seed": RANDOM_SEED,
        "pilot_pairs_per_species": N_PAIRS,
        "parameters": PARAMETERS
    }

    (OUT / "pilot_parameters.json").write_text(
        json.dumps(configuration, indent=2) + "\n"
    )

    summaries = []

    for species in SPECIES:

        summaries.append(
            run_species(species, qc)
        )

    summary = pd.DataFrame(summaries)

    summary.to_csv(
        OUT / "tfmodisco_pilot_qc.tsv",
        sep="\t",
        index=False
    )

    print("\n===== FINAL TF-MoDISco PILOT QC =====")

    print(summary.to_string(index=False))

    print("No model retraining performed.")

    print("No attribution recalculation performed.")

    print("No full-test clustering performed.")

    if summary["status"].eq("PASS").all():

        print("TF-MoDISco FORWARD-ONLY PILOT PASS")

    else:

        print("TF-MoDISco PILOT REQUIRES REVIEW")


if __name__ == "__main__":

    main()
