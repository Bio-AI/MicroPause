#!/usr/bin/env python3
"""Sample-size-matched MicroPause control for Figure 4."""

import argparse
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
FIG2 = ROOT / "12_figure2_micropause_prediction"
FIG4 = ROOT / "14_figure4_cross_species_prediction"

OUT = FIG4 / "02_downsampling"

BASE_SCRIPT = FIG2 / "00_scripts/02_train_micropause.py"
CROSS_SCRIPT = FIG4 / "00_scripts/01_evaluate_cross_species.py"

ECO_FILE = (
    FIG2 / "01_cleaned_datasets"
    / "ecoli_matched_201bp_cleaned.tsv.gz"
)

BSU_FILE = (
    FIG2 / "01_cleaned_datasets"
    / "bsub_matched_201bp_cleaned.tsv.gz"
)

SEEDS = (1, 2, 3)
LENGTH = 101

EXPECTED_FULL = {
    "train": 129816,
    "val": 29878,
}

TARGET_PAIRS = {
    "train": 19039,
    "val": 4987,
}

EXPECTED_TEST = {
    "ecoli": 28588,
    "bsub": 8268,
}

MODEL_NAME = "MicroPause-Eco-Downsampled"


def model_dir(seed):
    return OUT / f"ecoli_L101_seed{seed}"


def check_pairs(df, expected_pairs):
    """Require one positive and one negative per pair."""

    qc = df.groupby("pair_id")["label"].agg(
        ["size", "sum"]
    )

    if (
        len(qc) != expected_pairs
        or len(df) != 2 * expected_pairs
        or not (
            (qc["size"] == 2)
            & (qc["sum"] == 1)
        ).all()
    ):
        raise RuntimeError("Invalid pause/non-pause pairs")


def downsample(parts, seed):
    """Draw complete pairs independently within each split."""

    rng = np.random.default_rng(seed)

    selected = {}
    manifest = []

    for split in ("train", "val"):
        df = parts[split]

        check_pairs(
            df,
            EXPECTED_FULL[split] // 2,
        )

        pair_ids = np.sort(
            df["pair_id"].unique()
        )

        chosen = rng.choice(
            pair_ids,
            size=TARGET_PAIRS[split],
            replace=False,
        )

        sub = df.loc[
            df["pair_id"].isin(chosen)
        ].reset_index(drop=True)

        check_pairs(
            sub,
            TARGET_PAIRS[split],
        )

        selected[split] = sub

        manifest.append(pd.DataFrame({
            "split": split,
            "pair_id": np.sort(chosen),
        }))

        print(
            f"Seed={seed} split={split} "
            f"original_pairs={len(pair_ids)} "
            f"selected_pairs={len(chosen)} "
            f"selected_rows={len(sub)}",
            flush=True,
        )

    return selected, pd.concat(
        manifest,
        ignore_index=True,
    )


# ============================================================
# 1. Train one downsampled MicroPause model
# ============================================================

def train(seed):
    base = runpy.run_path(str(BASE_SCRIPT))

    original_loader = base["load_data"]
    original_main = base["main"]

    folder = model_dir(seed)

    if folder.exists():
        raise FileExistsError(
            f"Existing model directory: {folder}"
        )

    # Confirm the reference Bsu sample sizes.
    bsu, bsu_test_n = original_loader(BSU_FILE)

    for split in ("train", "val"):
        check_pairs(
            bsu[split],
            TARGET_PAIRS[split],
        )

    if bsu_test_n != EXPECTED_TEST["bsub"]:
        raise RuntimeError("Unexpected Bsu test size")

    del bsu

    def sampled_loader(path):
        if Path(path).resolve() != ECO_FILE.resolve():
            raise RuntimeError(
                "Downsampling must use the current Eco dataset"
            )

        full_parts, test_n = original_loader(path)

        if test_n != EXPECTED_TEST["ecoli"]:
            raise RuntimeError("Unexpected Eco test size")

        sampled_parts, manifest = downsample(
            full_parts,
            seed,
        )

        folder.mkdir(
            parents=True,
            exist_ok=False,
        )

        manifest.to_csv(
            folder / "sampled_pairs.tsv",
            sep="\t",
            index=False,
        )

        print(
            f"DOWNSAMPLING QC: PASS seed={seed}; "
            f"Test rows untouched={test_n}",
            flush=True,
        )

        return sampled_parts, test_n

    # Reuse the exact original training routine.
    # Changes apply only to this Python process.
    # No Figure 2 scripts or results are modified.
    g = original_main.__globals__

    g["OUTROOT"] = OUT
    g["load_data"] = sampled_loader

    old_argv = sys.argv[:]

    try:
        sys.argv = [
            str(BASE_SCRIPT),
            "--species", "ecoli",
            "--length", str(LENGTH),
            "--seed", str(seed),
        ]

        original_main()

    finally:
        sys.argv = old_argv

    required = [
        "sampled_pairs.tsv",
        "best_model.pt",
        "best_validation_predictions.tsv.gz",
        "training_history.tsv",
        "validation_metrics.tsv",
    ]

    for name in required:
        p = folder / name
        if not p.is_file() or p.stat().st_size == 0:
            raise RuntimeError(
                f"Missing training output: {p}"
            )

    print(
        f"DOWNSAMPLED TRAINING: PASS seed={seed}",
        flush=True,
    )


# ============================================================
# 2. Evaluate frozen models on both original test sets
# ============================================================

def evaluate():
    torch.set_num_threads(
        int(os.environ.get(
            "SLURM_CPUS_PER_TASK", "4"
        ))
    )
    torch.set_num_interop_threads(1)

    base = runpy.run_path(str(BASE_SCRIPT))
    cross = runpy.run_path(str(CROSS_SCRIPT))

    MicroPause = base["MicroPause"]
    encode = base["encode"]
    predict = cross["predict"]
    load_dataset = cross["load_dataset"]

    parts, test_n = base["load_data"](ECO_FILE)

    if test_n != EXPECTED_TEST["ecoli"]:
        raise RuntimeError("Unexpected Eco test size")

    tests = {}
    inputs = {}

    for species in ("ecoli", "bsub"):
        _, test = load_dataset(species)

        tests[species] = test

        inputs[species] = encode(
            test["sequence_201bp"].tolist(),
            LENGTH,
        )

        assert inputs[species].shape == (
            EXPECTED_TEST[species], 4, 101
        )

    # Existing full-data within/cross-species results.
    baseline = pd.read_csv(
        FIG4 / "01_test_evaluation"
        / "figure4_test_metrics.tsv",
        sep="\t",
    )

    expected_keys = {
        (source, target, seed)
        for source in ("ecoli", "bsub")
        for target in ("ecoli", "bsub")
        for seed in SEEDS
    }

    observed_keys = set(zip(
        baseline["source_species"],
        baseline["target_species"],
        baseline["seed"],
    ))

    if (
        len(baseline) != 12
        or observed_keys != expected_keys
        or not baseline["length_bp"].eq(101).all()
    ):
        raise RuntimeError(
            "Unexpected Figure 4 baseline records"
        )

    baseline["training_regime"] = "full"

    new_results = []
    new_predictions = []

    for seed in SEEDS:
        folder = model_dir(seed)

        # Verify the exact sampled pair manifest.
        selected, expected_manifest = downsample(
            parts,
            seed,
        )

        saved_manifest = pd.read_csv(
            folder / "sampled_pairs.tsv",
            sep="\t",
            dtype={"pair_id": str},
        )

        if not saved_manifest.equals(expected_manifest):
            raise RuntimeError(
                f"Seed {seed}: sampling manifest mismatch"
            )

        vm = pd.read_csv(
            folder / "validation_metrics.tsv",
            sep="\t",
        )

        if len(vm) != 1:
            raise RuntimeError("Invalid validation record")

        row = vm.iloc[0]

        if (
            int(row["train_rows"]) != 38078
            or int(row["validation_rows"]) != 9974
            or int(row["test_rows_held_out"]) != 28588
            or int(row["trainable_parameters"]) != 129409
        ):
            raise RuntimeError(
                f"Seed {seed}: invalid training configuration"
            )

        ck = torch.load(
            folder / "best_model.pt",
            map_location="cpu",
            weights_only=True,
        )

        if (
            ck["species"],
            ck["length_bp"],
            ck["seed"],
            ck["parameter_count"],
            ck["best_epoch"],
        ) != (
            "ecoli",
            101,
            seed,
            129409,
            int(row["best_epoch"]),
        ):
            raise RuntimeError(
                f"Seed {seed}: checkpoint mismatch"
            )

        model = MicroPause(LENGTH)

        model.load_state_dict(
            ck["model_state_dict"],
            strict=True,
        )

        model.eval()

        # Replay the original selected validation set.
        val = selected["val"]

        val_x = encode(
            val["sequence_201bp"].tolist(),
            LENGTH,
        )

        val_scores = predict(model, val_x)

        saved_val = pd.read_csv(
            folder / "best_validation_predictions.tsv.gz",
            sep="\t",
            dtype={"pair_id": str},
        )

        if (
            len(saved_val) != len(val)
            or not np.array_equal(
                saved_val["pair_id"],
                val["pair_id"],
            )
            or not np.array_equal(
                saved_val["label"],
                val["label"],
            )
            or not np.allclose(
                saved_val["pause_probability"],
                val_scores,
                atol=1e-5,
                rtol=0,
            )
        ):
            raise RuntimeError(
                f"Seed {seed}: validation replay mismatch"
            )

        val_ap = average_precision_score(
            val["label"], val_scores
        )
        val_auc = roc_auc_score(
            val["label"], val_scores
        )

        if (
            abs(val_ap - row["validation_AUPRC"]) > 1e-5
            or abs(val_auc - row["validation_AUROC"]) > 1e-5
        ):
            raise RuntimeError(
                f"Seed {seed}: validation metrics mismatch"
            )

        print(
            f"VALIDATION REPLAY PASS: seed={seed}",
            flush=True,
        )

        # Test both original species without fine-tuning.
        for target in ("ecoli", "bsub"):
            test = tests[target]
            y = test["label"].to_numpy()

            scores = predict(
                model,
                inputs[target],
            )

            ap = float(
                average_precision_score(y, scores)
            )

            auc = float(
                roc_auc_score(y, scores)
            )

            comparison = (
                "within_species"
                if target == "ecoli"
                else "cross_species"
            )

            new_results.append({
                "source_species": "ecoli",
                "target_species": target,
                "model": MODEL_NAME,
                "comparison": comparison,
                "training_regime": "downsampled",
                "length_bp": LENGTH,
                "seed": seed,
                "test_AUPRC": ap,
                "test_AUROC": auc,
                "test_rows": len(y),
                "test_positives": int(y.sum()),
                "test_negatives": int(len(y) - y.sum()),
            })

            new_predictions.append(pd.DataFrame({
                "source_species": "ecoli",
                "target_species": target,
                "model": MODEL_NAME,
                "length_bp": LENGTH,
                "seed": seed,
                "pair_id": test["pair_id"],
                "label": y,
                "pause_probability": scores,
            }))

            print(
                f"TEST Downsampled Eco -> {target} "
                f"seed={seed} "
                f"AUPRC={ap:.6f} "
                f"AUROC={auc:.6f} "
                f"n={len(y)}",
                flush=True,
            )

    # Combine the 12 existing and 6 new metric records.
    metrics = pd.concat(
        [
            baseline,
            pd.DataFrame(new_results),
        ],
        ignore_index=True,
    ).sort_values([
        "target_species",
        "model",
        "seed",
    ])

    predictions = pd.concat(
        new_predictions,
        ignore_index=True,
    )

    assert len(new_results) == 6
    assert len(metrics) == 18
    assert len(predictions) == 110568

    if predictions.duplicated([
        "source_species",
        "target_species",
        "seed",
        "pair_id",
        "label",
    ]).any():
        raise RuntimeError(
            "Duplicate test prediction records"
        )

    metrics.to_csv(
        OUT / "downsampling_test_metrics.tsv",
        sep="\t",
        index=False,
    )

    predictions.to_csv(
        OUT / "downsampling_test_predictions.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )

    print("\n===== FINAL PERFORMANCE SUMMARY =====")

    summary = metrics.groupby([
        "target_species",
        "model",
    ])[[
        "test_AUPRC",
        "test_AUROC",
    ]].agg(["mean", "std"])

    print(summary.round(6).to_string())

    print("\n===== EFFECT OF ECO DOWNSAMPLING =====")

    for target in ("ecoli", "bsub"):
        sub = metrics.loc[
            metrics["target_species"].eq(target)
            & metrics["source_species"].eq("ecoli")
        ]

        full = sub.loc[
            sub["training_regime"].eq("full")
        ]

        sampled = sub.loc[
            sub["training_regime"].eq("downsampled")
        ]

        for metric in ("test_AUPRC", "test_AUROC"):
            f = full[metric].mean()
            s = sampled[metric].mean()

            print(
                f"Eco -> {target} {metric}: "
                f"Full={f:.6f} "
                f"Downsampled={s:.6f} "
                f"Loss={f-s:+.6f}"
            )

    print("\nCombined metric records:", len(metrics))
    print("New prediction records:", len(predictions))
    print("DOWNSAMPLING TEST EVALUATION: PASS")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=("train", "evaluate"),
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
    )

    args = parser.parse_args()

    if args.mode == "train":
        if args.seed is None:
            parser.error("train requires --seed")

        train(args.seed)

    else:
        evaluate()


if __name__ == "__main__":
    main()
