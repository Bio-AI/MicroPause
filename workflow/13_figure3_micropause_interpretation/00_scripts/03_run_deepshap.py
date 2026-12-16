#!/usr/bin/env python
# Required Conda environment: ai
#SBATCH --job-name=mp_deepshap
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0-5%2
#SBATCH --output=workflow/13_figure3_micropause_interpretation/02_deepshap_results/00_logs/03_run_deepshap_%j.log
#SBATCH --open-mode=truncate

import os

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OMP_NUM_THREADS"] = os.environ.get(
    "SLURM_CPUS_PER_TASK", "4"
)
os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"]

import runpy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import torch

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

WORK = ROOT / "13_figure3_micropause_interpretation"

F2 = ROOT / "12_figure2_micropause_prediction"

QC = WORK / "01_deepshap_qc"

OUTROOT = WORK / "02_deepshap_results"

CORE = F2 / "00_scripts/02_train_micropause.py"

PILOT_SCRIPT = WORK / "00_scripts/01_test_deepshap.py"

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

ADDITIVITY_TOL = 1e-3

BASES = ["A", "C", "G", "T"]

COORDINATES = np.r_[
    np.arange(-51, 0),
    np.arange(1, 51)
]


# ============================================================
# 2. Reuse validated pilot functions
# ============================================================

helpers = runpy.run_path(str(PILOT_SCRIPT))

sha256 = helpers["sha256"]
prepare_data = helpers["prepare_data"]
load_model = helpers["load_model"]
predict = helpers["predict"]

core = runpy.run_path(str(CORE))

MicroPause = core["MicroPause"]
encode = core["encode"]


# ============================================================
# 3. Prepare the formal test dataset
# ============================================================

def prepare_test(path, species):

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

    assert test["label"].value_counts().to_dict() == {
        0: len(test) // 2,
        1: len(test) // 2
    }

    assert not test.duplicated(
        ["pair_id", "label"]
    ).any()

    pair_qc = test.groupby("pair_id")["label"].agg(
        ["size", "sum"]
    )

    assert pair_qc["size"].eq(2).all()
    assert pair_qc["sum"].eq(1).all()

    x = encode(
        test["sequence_201bp"].tolist(),
        LENGTH
    )

    x = np.ascontiguousarray(
        x,
        dtype=np.float32
    )

    assert x.shape == (
        len(test), 4, LENGTH
    )

    assert np.isin(x, [0, 1]).all()
    assert (x.sum(axis=1) == 1).all()

    test["sequence_101bp"] = (
        test["sequence_201bp"].str.slice(50, 151)
    )

    return test, torch.from_numpy(x)


# ============================================================
# 4. Normalize SHAP output
# ============================================================

def normalize_shap(values, expected_shape):

    if isinstance(values, list):

        assert len(values) == 1

        values = values[0]

    values = np.asarray(values)

    if values.ndim == 4:

        assert values.shape[-1] == 1

        values = values[..., 0]

    assert values.shape == expected_shape

    assert np.isfinite(values).all()

    return values.astype(
        np.float32,
        copy=False
    )


# ============================================================
# 5. Summarize positional and nucleotide contributions
# ============================================================

def summarize(test, x, raw, out):

    # Sum all four one-hot channel contributions
    # at each DNA position.

    position_scores = raw.sum(
        axis=1,
        dtype=np.float64
    )

    onehot = x.numpy()

    labels = test["label"].to_numpy()

    groups = {
        "all": np.ones(len(test), dtype=bool),
        "pause": labels == 1,
        "nonpause": labels == 0,
    }

    position_rows = []

    nucleotide_rows = []

    for group, mask in groups.items():

        for j, coordinate in enumerate(COORDINATES):

            scores = position_scores[mask, j]

            position_rows.append({
                "group": group,
                "position": int(coordinate),
                "n_sequences": int(mask.sum()),
                "mean_abs_contribution":
                    float(np.abs(scores).mean()),
                "mean_signed_contribution":
                    float(scores.mean())
            })

            for b, nucleotide in enumerate(BASES):

                selected = (
                    mask
                    & (onehot[:, b, j] == 1)
                )

                n = int(selected.sum())

                contribution = (
                    float(
                        position_scores[selected, j].mean()
                    )
                    if n > 0 else np.nan
                )

                nucleotide_rows.append({
                    "group": group,
                    "position": int(coordinate),
                    "nucleotide": nucleotide,
                    "n_observed": n,
                    "mean_signed_contribution":
                        contribution
                })

    positions = pd.DataFrame(position_rows)

    nucleotides = pd.DataFrame(nucleotide_rows)

    assert len(positions) == 3 * 101

    assert len(nucleotides) == 3 * 404

    positions.to_csv(
        out / "position_importance.tsv",
        sep="\t",
        index=False
    )

    nucleotides.to_csv(
        out / "nucleotide_contribution.tsv",
        sep="\t",
        index=False
    )

    print("\n===== Top 15 important positions =====")

    print(
        positions.loc[positions["group"].eq("all")]
        .sort_values(
            "mean_abs_contribution",
            ascending=False
        )
        .head(15)
        .to_string(index=False)
    )


# ============================================================
# 6. Main formal attribution analysis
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

    print("===== Formal MicroPause DeepSHAP =====")
    print("Species:", species)
    print("Model seed:", seed)
    print("SHAP version:", shap.__version__)
    print("PyTorch version:", torch.__version__)

    # Require the completed pilot and frozen inputs.

    assert (
        QC / f"{species}_pilot_inputs.tsv.gz"
    ).is_file()

    pilot_qc = pd.read_csv(
        QC / "tangermeme_pilot_qc.tsv",
        sep="\t"
    )

    record = pilot_qc.loc[
        pilot_qc["species"].eq(species)
        & pilot_qc["seed"].eq(seed)
        & pilot_qc["background"].eq(BACKGROUND)
    ]

    assert len(record) == 1

    record = record.iloc[0]

    assert record["status"] == "PASS"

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

    # Verify original input identity against pilot QC.

    data_hash = sha256(path)

    checkpoint_hash = sha256(checkpoint)

    core_hash = sha256(CORE)

    assert data_hash == record["dataset_sha256"]

    assert checkpoint_hash == record[
        "checkpoint_sha256"
    ]

    assert core_hash == record["core_sha256"]

    print("Input SHA256 verification: PASS")
    print("Frozen BG200 verification: PASS")
    print("Validation prediction replay: PASS")

    test, x = prepare_test(path, species)

    print("Test sequences:", len(test))
    print("Test positive:", int(test["label"].sum()))
    print("Test negative:", int((test["label"] == 0).sum()))

    # Construct one explainer per trained model.

    model.eval()

    explainer = shap.DeepExplainer(
        model,
        bg
    )

    baseline = float(
        np.asarray(
            explainer.expected_value
        ).reshape(-1)[0]
    )

    expected_baseline = float(
        predict(model, bg).mean()
    )

    assert abs(
        baseline - expected_baseline
    ) <= 1e-5

    assert abs(
        baseline - record["baseline_logit"]
    ) <= 1e-5

    print("Baseline logit:", baseline)

    raw = np.empty(
        (len(test), 4, LENGTH),
        dtype=np.float32
    )

    logits = np.empty(
        len(test),
        dtype=np.float32
    )

    errors = np.empty(
        len(test),
        dtype=np.float64
    )

    # Calculate SHAP values for all held-out test sequences.

    for start_idx in range(
        0, len(test), BATCH_SIZE
    ):

        stop_idx = min(
            start_idx + BATCH_SIZE,
            len(test)
        )

        batch = x[start_idx:stop_idx]

        batch_logits = predict(model, batch)

        values = explainer.shap_values(
            batch,
            check_additivity=True
        )

        values = normalize_shap(
            values,
            tuple(batch.shape)
        )

        reconstructed = (
            baseline
            + values.astype(
                np.float64
            ).sum(axis=(1, 2))
        )

        residual = np.abs(
            batch_logits - reconstructed
        )

        assert np.isfinite(residual).all()

        assert residual.max() <= ADDITIVITY_TOL, \
            f"Additivity failed: {residual.max()}"

        raw[start_idx:stop_idx] = values

        logits[start_idx:stop_idx] = batch_logits

        errors[start_idx:stop_idx] = residual

        if (
            start_idx % (BATCH_SIZE * 10) == 0
            or stop_idx == len(test)
        ):

            print(
                f"Completed {stop_idx}/{len(test)}; "
                f"max additivity error="
                f"{errors[:stop_idx].max():.3e}",
                flush=True
            )

    assert np.isfinite(raw).all()

    assert np.isfinite(logits).all()

    probabilities = torch.sigmoid(
        torch.from_numpy(logits)
    ).numpy()

    auprc = average_precision_score(
        test["label"],
        probabilities
    )

    auroc = roc_auc_score(
        test["label"],
        probabilities
    )

    # Verify that original inputs remain unchanged.

    assert sha256(path) == data_hash

    assert sha256(checkpoint) == checkpoint_hash

    assert sha256(CORE) == core_hash

    # Save the original four-channel SHAP matrices.

    raw_path = out / "raw_shap_attributions.npz"

    temp_path = out / ".raw_shap_attributions.tmp.npz"

    np.savez_compressed(
        temp_path,
        pair_id=test["pair_id"].to_numpy(dtype=str),
        label=test["label"].to_numpy(dtype=np.int8),
        sequence_101bp=test[
            "sequence_101bp"
        ].to_numpy(dtype=str),
        coordinates=COORDINATES,
        bases=np.asarray(BASES),
        shap_values=raw,
        logits=logits,
        baseline_logit=np.asarray(baseline)
    )

    temp_path.replace(raw_path)

    summarize(test, x, raw, out)

    runtime = time.perf_counter() - start

    summary = pd.DataFrame([{
        "species": species,
        "seed": seed,
        "length_bp": LENGTH,
        "background_n": len(bg),
        "background_group": BACKGROUND,
        "test_sequences": len(test),
        "test_AUPRC": auprc,
        "test_AUROC": auroc,
        "baseline_logit": baseline,
        "prediction_replay_max_error":
            replay_error,
        "additivity_mean_error":
            errors.mean(),
        "additivity_max_error":
            errors.max(),
        "runtime_minutes":
            runtime / 60,
        "dataset_sha256": data_hash,
        "checkpoint_sha256": checkpoint_hash,
        "core_sha256": core_hash,
        "raw_attribution_sha256":
            sha256(raw_path),
        "status": "PASS"
    }])

    summary.to_csv(
        out / "deepshap_qc_summary.tsv",
        sep="\t",
        index=False
    )

    print("\n===== Final QC =====")

    print("SHAP shape:", raw.shape)

    print("Test AUPRC:", auprc)

    print("Test AUROC:", auroc)

    print("Maximum additivity error:", errors.max())

    print("Original inputs unchanged: PASS")

    print("Output:", out)

    print("No model retraining performed.")

    print("No TF-MoDISco analysis performed.")

    print("FORMAL DEEPSHAP PASS")


if __name__ == "__main__":

    main()
