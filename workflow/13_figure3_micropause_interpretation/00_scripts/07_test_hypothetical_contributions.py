#!/usr/bin/env python
# Required Conda environment: tangermeme
#SBATCH --job-name=mp_hyp_qc
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=workflow/13_figure3_micropause_interpretation/03_hypothetical_qc/00_logs/07_test_hypothetical_contributions_%j.log
#SBATCH --open-mode=truncate

import os
import sys

sys.dont_write_bytecode = True

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import random
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from importlib.metadata import version


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

WORK = ROOT / "13_figure3_micropause_interpretation"

F2 = ROOT / "12_figure2_micropause_prediction"

QC = WORK / "01_deepshap_qc"

SHAP_ROOT = WORK / "02_deepshap_results"

OUT = WORK / "03_hypothetical_qc"

CORE = F2 / "00_scripts/02_train_micropause.py"

PILOT_SCRIPT = WORK / "00_scripts/01_test_deepshap.py"

SPECIES = ["ecoli", "bsub"]

TEST_COUNTS = {
    "ecoli": 28588,
    "bsub": 8268
}

SEED = 1

LENGTH = 101

N_PAIRS = 32

SAMPLE_SEED = 20261213

BACKGROUND = "BG200"

LOGIT_TOL = 1e-4

POSITION_TOL = 1e-4

ADDITIVITY_TOL = 1e-3

COORDINATES = np.r_[
    np.arange(-51, 0),
    np.arange(1, 51)
]


# ============================================================
# 2. Reuse validated functions
# ============================================================

helpers = runpy.run_path(str(PILOT_SCRIPT))

sha256 = helpers["sha256"]
prepare_data = helpers["prepare_data"]
load_model = helpers["load_model"]
predict = helpers["predict"]
calculate = helpers["calculate"]

core = runpy.run_path(str(CORE))

MicroPause = core["MicroPause"]
encode = core["encode"]


# ============================================================
# 3. Hypothetical contribution QC
# ============================================================

def run_species(species):

    print(f"\n===== {species} =====", flush=True)

    shap_dir = SHAP_ROOT / f"{species}_seed{SEED}"

    raw_path = shap_dir / "raw_shap_attributions.npz"

    manifest_path = (
        QC / f"{species}_pilot_inputs.tsv.gz"
    )

    assert manifest_path.is_file()

    record = pd.read_csv(
        shap_dir / "deepshap_qc_summary.tsv",
        sep="\t"
    )

    assert len(record) == 1

    record = record.iloc[0]

    assert record["status"] == "PASS"
    assert record["species"] == species
    assert record["seed"] == SEED
    assert record["length_bp"] == LENGTH
    assert record["background_group"] == BACKGROUND
    assert record["background_n"] == 200

    # Verify original DeepSHAP result integrity.

    raw_hash = sha256(raw_path)

    assert raw_hash == record["raw_attribution_sha256"]

    manifest_hash = sha256(manifest_path)

    # Reproduce the exact original pilot and BG200.

    path, pilot, pilot_x, backgrounds = prepare_data(
        species,
        encode
    )

    bg = backgrounds[BACKGROUND]

    assert tuple(bg.shape) == (200, 4, 101)

    assert sha256(manifest_path) == manifest_hash

    # Load original model.

    model, checkpoint, replay_error = load_model(
        species,
        SEED,
        MicroPause,
        pilot,
        pilot_x
    )

    original_hashes = {
        path: record["dataset_sha256"],
        checkpoint: record["checkpoint_sha256"],
        CORE: record["core_sha256"],
        raw_path: raw_hash,
        manifest_path: manifest_hash
    }

    for file, expected_hash in original_hashes.items():

        assert sha256(file) == expected_hash, file

    print("Original input SHA256: PASS")
    print("Frozen BG200: PASS")
    print("Validation prediction replay: PASS")

    # Read the original held-out test dataset.

    df = pd.read_csv(
        path,
        sep="\t",
        dtype={"pair_id": str}
    )

    test = (
        df.loc[df["split"].eq("test")]
        .sort_values(["pair_id", "label"])
        .reset_index(drop=True)
    )

    assert len(test) == TEST_COUNTS[species]

    assert not test.duplicated(
        ["pair_id", "label"]
    ).any()

    assert test.groupby("pair_id")["label"].agg(
        ["size", "sum"]
    ).eq(
        {"size": 2, "sum": 1}
    ).all().all()

    test["sequence_101bp"] = (
        test["sequence_201bp"].str.slice(50, 151)
    )

    # Select 32 complete matched test pairs.

    pair_ids = sorted(test["pair_id"].unique())

    selected_ids = random.Random(
        SAMPLE_SEED
    ).sample(pair_ids, N_PAIRS)

    idx = np.flatnonzero(
        test["pair_id"].isin(selected_ids).to_numpy()
    )

    subset = test.iloc[idx].reset_index(drop=True)

    assert len(subset) == 64

    assert subset["label"].value_counts().to_dict() == {
        0: 32,
        1: 32
    }

    # Recover the identical sequences from saved SHAP results.

    with np.load(raw_path, allow_pickle=False) as data:

        np.testing.assert_array_equal(
            data["pair_id"],
            test["pair_id"].to_numpy(dtype=str)
        )

        np.testing.assert_array_equal(
            data["label"],
            test["label"].to_numpy()
        )

        np.testing.assert_array_equal(
            data["sequence_101bp"],
            test["sequence_101bp"].to_numpy(dtype=str)
        )

        np.testing.assert_array_equal(
            data["coordinates"],
            COORDINATES
        )

        np.testing.assert_array_equal(
            data["bases"],
            np.asarray(["A", "C", "G", "T"])
        )

        raw = data["shap_values"][idx]

        saved_logits = data["logits"][idx]

        saved_baseline = float(
            data["baseline_logit"].item()
        )

    assert raw.shape == (64, 4, 101)

    assert np.isfinite(raw).all()

    # Encode selected sequences.

    onehot = np.ascontiguousarray(
        encode(
            subset["sequence_201bp"].tolist(),
            LENGTH
        ),
        dtype=np.float32
    )

    assert onehot.shape == (64, 4, 101)

    assert np.isin(onehot, [0, 1]).all()

    assert (onehot.sum(axis=1) == 1).all()

    x = torch.from_numpy(onehot)

    # Replay original test logits and baseline.

    logits = predict(model, x)

    logit_error = float(
        np.abs(logits - saved_logits).max()
    )

    assert logit_error <= LOGIT_TOL

    baseline = float(
        predict(model, bg).mean()
    )

    baseline_error = abs(
        baseline - saved_baseline
    )

    assert baseline_error <= 1e-5

    assert abs(
        saved_baseline - record["baseline_logit"]
    ) <= 1e-5

    print("Identical test sequences: PASS")
    print("Test sequences:", len(subset))
    print("Pause: 32")
    print("Nonpause: 32")
    print("Test logit replay error:", logit_error)
    print("Baseline replay error:", baseline_error)

    # Original position contribution.

    shap_position = raw.sum(
        axis=1,
        dtype=np.float64
    )

    # Compute hypothetical contribution using validated
    # Tangermeme implementation and identical BG200.

    result = calculate(
        model,
        x,
        bg,
        engine="tangermeme"
    )

    hypothetical = result["raw"]

    assert hypothetical.shape == (64, 4, 101)

    assert np.isfinite(hypothetical).all()

    # Actual nucleotide contributions.

    observed = hypothetical * onehot

    hyp_position = observed.sum(
        axis=1,
        dtype=np.float64
    )

    # Compare position contributions.

    diff = np.abs(
        hyp_position - shap_position
    )

    max_diff = float(diff.max())

    mean_diff = float(diff.mean())

    relative_l1 = float(
        diff.sum()
        / max(np.abs(shap_position).sum(), 1e-12)
    )

    correlation = float(
        np.corrcoef(
            shap_position.ravel(),
            hyp_position.ravel()
        )[0, 1]
    )

    assert np.isfinite(correlation)

    assert max_diff <= POSITION_TOL, (
        f"Position contribution mismatch: {max_diff}"
    )

    # Independently verify additivity.

    shap_error = float(
        np.abs(
            saved_baseline
            + shap_position.sum(axis=1)
            - saved_logits
        ).max()
    )

    hyp_error = float(
        np.abs(
            baseline
            + hyp_position.sum(axis=1)
            - logits
        ).max()
    )

    assert shap_error <= ADDITIVITY_TOL

    assert hyp_error <= ADDITIVITY_TOL

    assert abs(
        result["baseline"] - baseline
    ) <= 1e-5

    # Confirm that original files remain unchanged.

    for file, expected_hash in original_hashes.items():

        assert sha256(file) == expected_hash, file

    # Save the technical QC results only.

    output = OUT / (
        f"{species}_seed1_hypothetical_pilot.npz"
    )

    np.savez_compressed(
        output,
        pair_id=subset["pair_id"].to_numpy(dtype=str),
        label=subset["label"].to_numpy(dtype=np.int8),
        sequence_101bp=subset[
            "sequence_101bp"
        ].to_numpy(dtype=str),
        coordinates=COORDINATES,
        bases=np.asarray(["A", "C", "G", "T"]),
        onehot=onehot,
        hypothetical_contribs=hypothetical,
        observed_contribs=observed,
        shap_position_scores=shap_position,
        hypothetical_position_scores=hyp_position,
        logits=logits,
        baseline_logit=np.asarray(baseline)
    )

    subset[
        ["pair_id", "label", "sequence_101bp"]
    ].to_csv(
        OUT / f"{species}_pilot_test_sequences.tsv",
        sep="\t",
        index=False
    )

    summary = {
        "species": species,
        "seed": SEED,
        "test_sequences": len(subset),
        "background_n": len(bg),
        "sample_seed": SAMPLE_SEED,
        "baseline_logit": baseline,
        "logit_replay_max_error": logit_error,
        "baseline_replay_error": baseline_error,
        "shap_additivity_max_error": shap_error,
        "hypothetical_additivity_max_error": hyp_error,
        "position_max_abs_difference": max_diff,
        "position_mean_abs_difference": mean_diff,
        "position_relative_L1_difference": relative_l1,
        "position_pearson_r": correlation,
        "runtime_seconds": result["seconds"],
        "dataset_sha256": sha256(path),
        "checkpoint_sha256": sha256(checkpoint),
        "background_manifest_sha256": manifest_hash,
        "core_sha256": sha256(CORE),
        "original_shap_sha256": raw_hash,
        "output_sha256": sha256(output),
        "status": "PASS"
    }

    for key, value in summary.items():

        print(f"{key}: {value}")

    print("Original inputs unchanged: PASS")

    print(f"{species} HYPOTHETICAL QC PASS")

    return summary


# ============================================================
# 4. Main
# ============================================================

def main():

    torch.set_num_threads(4)

    torch.set_num_interop_threads(1)

    print("===== Hypothetical contribution pilot =====")

    print("PyTorch:", torch.__version__)

    print("Tangermeme:", version("tangermeme"))

    summaries = []

    for species in SPECIES:

        summaries.append(
            run_species(species)
        )

    summary = pd.DataFrame(summaries)

    assert len(summary) == 2

    assert summary["status"].eq("PASS").all()

    summary.to_csv(
        OUT / "hypothetical_pilot_qc.tsv",
        sep="\t",
        index=False
    )

    print("\n===== FINAL HYPOTHETICAL QC =====")

    print("Species: 2")
    print("Models: 2")
    print("Total test sequences: 128")
    print("Frozen BG200: PASS")
    print("Prediction replay: PASS")
    print("Position contribution consistency: PASS")
    print("Additivity: PASS")
    print("Original input integrity: PASS")
    print("No model retraining performed.")
    print("No TF-MoDISco clustering performed.")

    print("HYPOTHETICAL CONTRIBUTION PILOT PASS")


if __name__ == "__main__":

    main()
