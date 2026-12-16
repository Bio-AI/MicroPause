#!/usr/bin/env python
# Required Conda environment: tangermeme
#SBATCH --job-name=mp_hyp
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0-5%2
#SBATCH --output=workflow/13_figure3_micropause_interpretation/04_hypothetical_results/00_logs/08_run_hypothetical_contributions_%j.log
#SBATCH --open-mode=truncate

import os
import sys

sys.dont_write_bytecode = True

os.environ["OMP_NUM_THREADS"] = os.environ.get(
    "SLURM_CPUS_PER_TASK", "4"
)
os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"]

import runpy
import time

from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

WORK = ROOT / "13_figure3_micropause_interpretation"

F2 = ROOT / "12_figure2_micropause_prediction"

CORE = F2 / "00_scripts/02_train_micropause.py"

PILOT_SCRIPT = WORK / "00_scripts/01_test_deepshap.py"

SHAP_ROOT = WORK / "02_deepshap_results"

PILOT_QC = WORK / "03_hypothetical_qc"

OUTROOT = WORK / "04_hypothetical_results"

JOBS = [
    ("ecoli", 1),
    ("ecoli", 2),
    ("ecoli", 3),
    ("bsub", 1),
    ("bsub", 2),
    ("bsub", 3),
]

TEST_COUNTS = {
    "ecoli": 28588,
    "bsub": 8268,
}

LENGTH = 101

BATCH_SIZE = 64

BACKGROUND = "BG200"

POSITION_TOL = 1e-4

LOGIT_TOL = 1e-4

ADDITIVITY_TOL = 1e-3

BASES = np.asarray(["A", "C", "G", "T"])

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
# 3. Main formal attribution analysis
# ============================================================

def main():

    start = time.perf_counter()

    torch.set_num_threads(
        int(os.environ.get(
            "SLURM_CPUS_PER_TASK", "4"
        ))
    )

    torch.set_num_interop_threads(1)

    task_id = int(
        os.environ["SLURM_ARRAY_TASK_ID"]
    )

    species, seed = JOBS[task_id]

    out = OUTROOT / f"{species}_seed{seed}"

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    print("===== Formal hypothetical contributions =====")

    print("Species:", species)
    print("Seed:", seed)
    print("PyTorch:", torch.__version__)
    print("Tangermeme:", version("tangermeme"))

    assert version("tangermeme") == "1.5.0"

    # --------------------------------------------------------
    # 3.1 Require completed pilot QC
    # --------------------------------------------------------

    pilot_qc = pd.read_csv(
        PILOT_QC / "hypothetical_pilot_qc.tsv",
        sep="\t"
    )

    assert len(pilot_qc) == 2

    assert pilot_qc["status"].eq("PASS").all()

    pilot_record = pilot_qc.loc[
        pilot_qc["species"].eq(species)
    ]

    assert len(pilot_record) == 1

    pilot_record = pilot_record.iloc[0]

    assert pilot_record["background_n"] == 200

    assert (
        pilot_record["position_max_abs_difference"]
        <= POSITION_TOL
    )

    pilot_output = (
        PILOT_QC
        / f"{species}_seed1_hypothetical_pilot.npz"
    )

    assert sha256(pilot_output) == pilot_record[
        "output_sha256"
    ]

    print("Hypothetical pilot QC: PASS")

    # --------------------------------------------------------
    # 3.2 Verify original DeepSHAP files
    # --------------------------------------------------------

    shap_dir = SHAP_ROOT / f"{species}_seed{seed}"

    raw_path = shap_dir / "raw_shap_attributions.npz"

    record = pd.read_csv(
        shap_dir / "deepshap_qc_summary.tsv",
        sep="\t"
    )

    assert len(record) == 1

    record = record.iloc[0]

    assert record["status"] == "PASS"
    assert record["species"] == species
    assert record["seed"] == seed
    assert record["length_bp"] == LENGTH
    assert record["background_group"] == BACKGROUND
    assert record["background_n"] == 200

    assert record["test_sequences"] == TEST_COUNTS[species]

    assert sha256(raw_path) == record[
        "raw_attribution_sha256"
    ]

    # --------------------------------------------------------
    # 3.3 Reproduce frozen background and model
    # --------------------------------------------------------

    manifest_path = (
        WORK / "01_deepshap_qc"
        / f"{species}_pilot_inputs.tsv.gz"
    )

    assert sha256(manifest_path) == pilot_record[
        "background_manifest_sha256"
    ]

    path, pilot, pilot_x, backgrounds = prepare_data(
        species,
        encode
    )

    bg = backgrounds[BACKGROUND]

    assert tuple(bg.shape) == (200, 4, 101)

    model, checkpoint, replay_error = load_model(
        species,
        seed,
        MicroPause,
        pilot,
        pilot_x
    )

    original_hashes = {
        path: record["dataset_sha256"],
        checkpoint: record["checkpoint_sha256"],
        CORE: record["core_sha256"],
        raw_path: record["raw_attribution_sha256"],
        manifest_path: pilot_record[
            "background_manifest_sha256"
        ],
        PILOT_SCRIPT: sha256(PILOT_SCRIPT),
    }

    assert (
        record["dataset_sha256"]
        == pilot_record["dataset_sha256"]
    )

    for file, expected_hash in original_hashes.items():

        assert sha256(file) == expected_hash, file

    print("Original input SHA256: PASS")
    print("Frozen BG200: PASS")
    print("Validation prediction replay: PASS")

    # --------------------------------------------------------
    # 3.4 Load all held-out test sequences
    # --------------------------------------------------------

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

    n = len(test)

    assert n == TEST_COUNTS[species]

    assert test["label"].value_counts().to_dict() == {
        0: n // 2,
        1: n // 2
    }

    assert not test.duplicated(
        ["pair_id", "label"]
    ).any()

    pair_qc = test.groupby("pair_id")["label"].agg(
        ["size", "sum"]
    )

    assert pair_qc["size"].eq(2).all()
    assert pair_qc["sum"].eq(1).all()

    test["sequence_101bp"] = (
        test["sequence_201bp"].str.slice(50, 151)
    )

    onehot = np.ascontiguousarray(
        encode(
            test["sequence_201bp"].tolist(),
            LENGTH
        ),
        dtype=np.float32
    )

    assert onehot.shape == (n, 4, LENGTH)

    assert np.isin(onehot, [0, 1]).all()

    assert (onehot.sum(axis=1) == 1).all()

    x = torch.from_numpy(onehot)

    # --------------------------------------------------------
    # 3.5 Load original position contributions
    # --------------------------------------------------------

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
            BASES
        )

        raw = data["shap_values"]

        saved_logits = data["logits"]

        saved_baseline = float(
            data["baseline_logit"].item()
        )

    assert raw.shape == (n, 4, LENGTH)
    assert saved_logits.shape == (n,)

    assert np.isfinite(raw).all()
    assert np.isfinite(saved_logits).all()

    shap_position = raw.sum(
        axis=1,
        dtype=np.float64
    )

    del raw

    baseline = float(
        predict(model, bg).mean()
    )

    assert abs(
        baseline - saved_baseline
    ) <= 1e-5

    assert abs(
        baseline - record["baseline_logit"]
    ) <= 1e-5

    print("Identical test sequences: PASS")
    print("Test sequences:", n)
    print("Pause:", n // 2)
    print("Nonpause:", n // 2)
    print("Baseline logit:", baseline)

    # --------------------------------------------------------
    # 3.6 Formal hypothetical contribution calculation
    # --------------------------------------------------------

    hypothetical = np.empty(
        (n, 4, LENGTH),
        dtype=np.float32
    )

    logits = np.empty(
        n,
        dtype=np.float32
    )

    position_max_error = 0.0
    logit_max_error = 0.0
    additivity_max_error = 0.0

    model.eval()

    for start_idx in range(0, n, BATCH_SIZE):

        stop_idx = min(
            start_idx + BATCH_SIZE,
            n
        )

        batch = x[start_idx:stop_idx]

        batch_onehot = onehot[start_idx:stop_idx]

        batch_logits = predict(model, batch)

        logit_error = float(
            np.abs(
                batch_logits
                - saved_logits[start_idx:stop_idx]
            ).max()
        )

        assert logit_error <= LOGIT_TOL

        result = calculate(
            model,
            batch,
            bg,
            engine="tangermeme"
        )

        values = np.asarray(
            result["raw"],
            dtype=np.float32
        )

        assert values.shape == tuple(batch.shape)

        assert np.isfinite(values).all()

        assert abs(
            result["baseline"] - baseline
        ) <= 1e-5

        observed_position = (
            values * batch_onehot
        ).sum(
            axis=1,
            dtype=np.float64
        )

        position_error = float(
            np.abs(
                observed_position
                - shap_position[start_idx:stop_idx]
            ).max()
        )

        # Record local discrepancies without terminating.
        # Full-dataset consistency is evaluated after calculation.
        assert np.isfinite(position_error)

        reconstructed = (
            baseline
            + observed_position.sum(axis=1)
        )

        additivity_error = float(
            np.abs(
                reconstructed - batch_logits
            ).max()
        )

        assert additivity_error <= ADDITIVITY_TOL

        hypothetical[start_idx:stop_idx] = values

        logits[start_idx:stop_idx] = batch_logits

        position_max_error = max(
            position_max_error,
            position_error
        )

        logit_max_error = max(
            logit_max_error,
            logit_error
        )

        additivity_max_error = max(
            additivity_max_error,
            additivity_error
        )

        if (
            start_idx % (BATCH_SIZE * 10) == 0
            or stop_idx == n
        ):

            elapsed = (
                time.perf_counter() - start
            ) / 60

            print(
                f"Completed {stop_idx}/{n}; "
                f"position_error={position_max_error:.3e}; "
                f"additivity_error={additivity_max_error:.3e}; "
                f"elapsed={elapsed:.2f} min",
                flush=True
            )

    # --------------------------------------------------------
    # 3.7 Final full-dataset QC
    # --------------------------------------------------------

    assert np.isfinite(hypothetical).all()

    assert np.isfinite(logits).all()

    hypothetical_position = (
        hypothetical * onehot
    ).sum(
        axis=1,
        dtype=np.float64
    )

    diff = np.abs(
        hypothetical_position - shap_position
    )

    relative_l1 = float(
        diff.sum()
        / max(np.abs(shap_position).sum(), 1e-12)
    )

    correlation = float(
        np.corrcoef(
            shap_position.ravel(),
            hypothetical_position.ravel()
        )[0, 1]
    )

    assert np.isfinite(correlation)

    assert np.isfinite(diff).all()

    # Full-dataset discrepancy diagnostics.

    error_quantiles = np.quantile(
        diff,
        [0.50, 0.95, 0.99, 0.999]
    )

    n_positions_over_tol = int(
        (diff > POSITION_TOL).sum()
    )

    n_sequences_over_tol = int(
        (diff.max(axis=1) > POSITION_TOL).sum()
    )

    worst_row, worst_col = np.unravel_index(
        np.argmax(diff),
        diff.shape
    )

    position_status = (
        "PASS"
        if diff.max() <= POSITION_TOL
        else "REVIEW"
    )

    print("\n===== Position discrepancy diagnostics =====")

    print("Position tolerance:", POSITION_TOL)
    print("Compared positions:", diff.size)
    print("Median absolute difference:", error_quantiles[0])
    print("P95 absolute difference:", error_quantiles[1])
    print("P99 absolute difference:", error_quantiles[2])
    print("P99.9 absolute difference:", error_quantiles[3])
    print("Maximum absolute difference:", diff.max())

    print("Positions exceeding tolerance:",
          n_positions_over_tol)

    print("Positions exceeding tolerance (%):",
          100 * n_positions_over_tol / diff.size)

    print("Sequences exceeding tolerance:",
          n_sequences_over_tol)

    print("Sequences exceeding tolerance (%):",
          100 * n_sequences_over_tol / n)

    print("Worst pair ID:",
          test.iloc[worst_row]["pair_id"])

    print("Worst label:",
          test.iloc[worst_row]["label"])

    print("Worst position:",
          COORDINATES[worst_col])

    print("Original SHAP contribution:",
          shap_position[worst_row, worst_col])

    print("Hypothetical observed contribution:",
          hypothetical_position[worst_row, worst_col])

    print("Position consistency status:",
          position_status)

    shap_additivity_error = float(
        np.abs(
            saved_baseline
            + shap_position.sum(axis=1)
            - saved_logits
        ).max()
    )

    assert shap_additivity_error <= ADDITIVITY_TOL

    # Replay the previously calculated pilot values
    # for seed 1 using exact pair and label identities.

    pilot_replay_error = np.nan

    if seed == 1:

        with np.load(
            pilot_output,
            allow_pickle=False
        ) as data:

            keys = pd.MultiIndex.from_arrays([
                data["pair_id"],
                data["label"]
            ])

            test_keys = pd.MultiIndex.from_frame(
                test[["pair_id", "label"]]
            )

            idx = test_keys.get_indexer(keys)

            assert (idx >= 0).all()

            np.testing.assert_array_equal(
                test["sequence_101bp"]
                .iloc[idx].to_numpy(dtype=str),
                data["sequence_101bp"]
            )

            pilot_replay_error = float(
                np.abs(
                    hypothetical[idx]
                    - data["hypothetical_contribs"]
                ).max()
            )

            assert pilot_replay_error <= POSITION_TOL

        print("Hypothetical pilot replay: PASS")

    for file, expected_hash in original_hashes.items():

        assert sha256(file) == expected_hash, file

    print("Original inputs unchanged: PASS")

    # --------------------------------------------------------
    # 3.8 Save formal hypothetical matrices
    # --------------------------------------------------------

    output = out / "hypothetical_contributions.npz"

    temp = out / ".hypothetical_contributions.tmp.npz"

    np.savez_compressed(
        temp,

        pair_id=test["pair_id"].to_numpy(dtype=str),

        label=test["label"].to_numpy(dtype=np.int8),

        sequence_101bp=test[
            "sequence_101bp"
        ].to_numpy(dtype=str),

        coordinates=COORDINATES,

        bases=BASES,

        onehot=onehot,

        hypothetical_contribs=hypothetical,

        logits=logits,

        baseline_logit=np.asarray(baseline)
    )

    temp.replace(output)

    runtime = (
        time.perf_counter() - start
    ) / 60

    summary = {
        "species": species,
        "seed": seed,
        "length_bp": LENGTH,
        "test_sequences": n,
        "test_positive": n // 2,
        "test_negative": n // 2,
        "background_n": 200,
        "baseline_logit": baseline,
        "validation_replay_max_error": replay_error,
        "logit_replay_max_error": logit_max_error,
        "shap_additivity_max_error": shap_additivity_error,
        "hypothetical_additivity_max_error":
            additivity_max_error,
        "position_max_abs_difference": float(diff.max()),
        "position_mean_abs_difference": float(diff.mean()),
        "position_relative_L1_difference": relative_l1,
        "position_pearson_r": correlation,
        "pilot_replay_max_error": pilot_replay_error,
        "runtime_minutes": runtime,
        "dataset_sha256": original_hashes[path],
        "checkpoint_sha256": original_hashes[checkpoint],
        "background_manifest_sha256":
            original_hashes[manifest_path],
        "core_sha256": original_hashes[CORE],
        "original_shap_sha256": original_hashes[raw_path],
        "helper_script_sha256": original_hashes[PILOT_SCRIPT],
        "output_sha256": sha256(output),
        "position_error_median": float(error_quantiles[0]),
        "position_error_P95": float(error_quantiles[1]),
        "position_error_P99": float(error_quantiles[2]),
        "position_error_P999": float(error_quantiles[3]),
        "positions_compared": int(diff.size),
        "positions_over_tolerance": n_positions_over_tol,
        "positions_over_tolerance_pct":
            100 * n_positions_over_tol / diff.size,
        "sequences_over_tolerance": n_sequences_over_tol,
        "sequences_over_tolerance_pct":
            100 * n_sequences_over_tol / n,
        "worst_pair_id": test.iloc[worst_row]["pair_id"],
        "worst_label": int(test.iloc[worst_row]["label"]),
        "worst_position": int(COORDINATES[worst_col]),
        "worst_shap_contribution":
            float(shap_position[worst_row, worst_col]),
        "worst_hypothetical_contribution":
            float(hypothetical_position[worst_row, worst_col]),
        "status": position_status
    }

    pd.DataFrame([summary]).to_csv(
        out / "hypothetical_qc_summary.tsv",
        sep="\t",
        index=False
    )

    print("\n===== FINAL HYPOTHETICAL QC =====")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print("Matrix shape:", hypothetical.shape)

    print("Output:", output)

    print("No model retraining performed.")

    print("No TF-MoDISco clustering performed.")

    print("FORMAL HYPOTHETICAL CONTRIBUTION CALCULATION COMPLETE")
    print("FINAL QC STATUS:", position_status)

    if position_status == "REVIEW":
        print("Do not use for TF-MoDISco before QC review.")


if __name__ == "__main__":

    main()
