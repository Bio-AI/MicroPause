#!/usr/bin/env python3
"""Reciprocal zero-shot cross-species evaluation of MicroPause at 101 bp."""

import os
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
FIG2 = ROOT / "12_figure2_micropause_prediction"
WORK = ROOT / "14_figure4_cross_species_prediction"

DATA = FIG2 / "01_cleaned_datasets"
MODELS = FIG2 / "02_training_results"
BASELINE = FIG2 / "04_figure2b_test_evaluation"
OUT = WORK / "01_test_evaluation"

LENGTH = 101
SPECIES = ("ecoli", "bsub")
SEEDS = (1, 2, 3)

EXPECTED_TEST = {
    "ecoli": 28588,
    "bsub": 8268,
}

MODEL_NAMES = {
    "ecoli": "MicroPause-Eco",
    "bsub": "MicroPause-Bsu",
}

RC = str.maketrans("ACGT", "TGCA")


def load_dataset(species):
    path = DATA / f"{species}_matched_201bp_cleaned.tsv.gz"

    df = pd.read_csv(
        path,
        sep="\t",
        usecols=[
            "pair_id", "split", "label", "sequence_201bp"
        ],
        dtype={
            "pair_id": str,
            "split": str,
            "label": "int8",
            "sequence_201bp": str,
        },
    )

    if not df["split"].isin(["train", "val", "test"]).all():
        raise RuntimeError(f"{species}: invalid split")

    if not df["label"].isin([0, 1]).all():
        raise RuntimeError(f"{species}: invalid label")

    if not df["sequence_201bp"].str.fullmatch("[ACGT]{201}").all():
        raise RuntimeError(f"{species}: invalid DNA sequence")

    test = df.loc[
        df["split"].eq("test")
    ].reset_index(drop=True)

    if len(test) != EXPECTED_TEST[species]:
        raise RuntimeError(f"{species}: test count mismatch")

    pair_qc = test.groupby("pair_id")["label"].agg(
        ["size", "sum"]
    )

    if not (
        (pair_qc["size"] == 2)
        & (pair_qc["sum"] == 1)
    ).all():
        raise RuntimeError(f"{species}: invalid test pairs")

    print(
        f"{species}: "
        f"train={df['split'].eq('train').sum()} "
        f"val={df['split'].eq('val').sum()} "
        f"test={len(test)}",
        flush=True,
    )

    return df, test


def canonical(seq):
    rc = seq.translate(RC)[::-1]
    return min(seq, rc)


def check_cross_species_overlap(source, target, datasets, tests):
    """Check exact and reverse-complement-equivalent 101bp windows."""

    source_df = datasets[source]

    source_sequences = source_df.loc[
        source_df["split"].isin(["train", "val"]),
        "sequence_201bp",
    ].str.slice(50, 151)

    source_keys = {
        canonical(seq) for seq in source_sequences
    }

    target_sequences = tests[target][
        "sequence_201bp"
    ].str.slice(50, 151)

    overlap = target_sequences.map(
        lambda seq: canonical(seq) in source_keys
    )

    n_overlap = int(overlap.sum())

    print(
        f"OVERLAP QC: {source} -> {target}: "
        f"overlapping_test_rows={n_overlap}; "
        f"affected_pairs="
        f"{tests[target].loc[overlap, 'pair_id'].nunique()}",
        flush=True,
    )

    return n_overlap


@torch.inference_mode()
def predict(model, x, batch_size=1024):
    model.eval()
    probabilities = []

    for start in range(0, len(x), batch_size):
        batch = torch.from_numpy(
            x[start:start + batch_size]
        )

        logits = model(batch)

        probabilities.append(
            torch.sigmoid(logits).cpu().numpy()
        )

    scores = np.concatenate(probabilities).reshape(-1)

    if (
        len(scores) != len(x)
        or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
    ):
        raise RuntimeError("Invalid prediction probabilities")

    return scores


def main():
    torch.set_num_threads(
        int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    )
    torch.set_num_interop_threads(1)

    # Reuse the current Figure 2 architecture and encoder.
    module = runpy.run_path(
        str(FIG2 / "00_scripts/02_train_micropause.py")
    )

    MicroPause = module["MicroPause"]
    encode = module["encode"]

    # ========================================================
    # 1. Load current cleaned datasets
    # ========================================================

    datasets = {}
    tests = {}

    for species in SPECIES:
        datasets[species], tests[species] = load_dataset(species)

    # ========================================================
    # 2. Cross-species sequence overlap QC
    # ========================================================

    overlap_counts = [
        check_cross_species_overlap(
            source, target, datasets, tests
        )
        for source, target in [
            ("ecoli", "bsub"),
            ("bsub", "ecoli"),
        ]
    ]

    if any(overlap_counts):
        raise RuntimeError(
            "Cross-species sequence overlap detected. "
            "No samples were removed. Review required."
        )

    print("CROSS-SPECIES OVERLAP QC: PASS", flush=True)

    # ========================================================
    # 3. Read existing within-species test performance
    # ========================================================

    baseline = pd.read_csv(
        BASELINE / "figure2b_test_metrics.tsv",
        sep="\t",
    )

    baseline = baseline.loc[
        baseline["length_bp"].eq(LENGTH)
        & baseline["model"].eq("MicroPause")
    ].copy()

    baseline["seed"] = pd.to_numeric(
        baseline["seed"]
    ).astype(int)

    expected_keys = {
        (species, seed)
        for species in SPECIES
        for seed in SEEDS
    }

    if (
        len(baseline) != 6
        or set(zip(
            baseline["species"], baseline["seed"]
        )) != expected_keys
    ):
        raise RuntimeError(
            "Unexpected within-species baseline records"
        )

    # Confirm that Figure 2B evaluated the same test examples.
    baseline_pred = pd.read_csv(
        BASELINE / "figure2b_test_predictions.tsv.gz",
        sep="\t",
        usecols=[
            "species", "length_bp", "model",
            "seed", "pair_id", "label"
        ],
        dtype={"pair_id": str},
    )

    baseline_pred = baseline_pred.loc[
        baseline_pred["length_bp"].eq(LENGTH)
        & baseline_pred["model"].eq("MicroPause")
    ].copy()

    baseline_pred["seed"] = pd.to_numeric(
        baseline_pred["seed"]
    ).astype(int)

    results = []
    predictions = []

    for target in SPECIES:
        test = tests[target]

        expected_test_keys = set(
            zip(test["pair_id"], test["label"])
        )

        for seed in SEEDS:
            old_pred = baseline_pred.loc[
                baseline_pred["species"].eq(target)
                & baseline_pred["seed"].eq(seed)
            ]

            if (
                len(old_pred) != len(test)
                or set(zip(
                    old_pred["pair_id"],
                    old_pred["label"],
                )) != expected_test_keys
            ):
                raise RuntimeError(
                    f"{target} seed{seed}: "
                    "within-species test identity mismatch"
                )

            row = baseline.loc[
                baseline["species"].eq(target)
                & baseline["seed"].eq(seed)
            ].iloc[0]

            if int(row["test_rows"]) != len(test):
                raise RuntimeError("Baseline test count mismatch")

            results.append({
                "source_species": target,
                "target_species": target,
                "model": MODEL_NAMES[target],
                "comparison": "within_species",
                "length_bp": LENGTH,
                "seed": seed,
                "test_AUPRC": float(row["test_AUPRC"]),
                "test_AUROC": float(row["test_AUROC"]),
                "test_rows": len(test),
                "test_positives": int(test["label"].sum()),
                "test_negatives": int(
                    len(test) - test["label"].sum()
                ),
            })

    print("WITHIN-SPECIES BASELINE QC: PASS", flush=True)

    # ========================================================
    # 4. Reciprocal cross-species prediction
    # ========================================================

    for source, target in [
        ("ecoli", "bsub"),
        ("bsub", "ecoli"),
    ]:
        test = tests[target]

        x = encode(
            test["sequence_201bp"].tolist(),
            LENGTH,
        )

        if x.shape != (len(test), 4, 101):
            raise RuntimeError("Expected true 4 x 101 DNA input")

        y = test["label"].to_numpy()

        for seed in SEEDS:
            checkpoint = (
                MODELS
                / f"{source}_L101_seed{seed}"
                / "best_model.pt"
            )

            ck = torch.load(
                checkpoint,
                map_location="cpu",
                weights_only=True,
            )

            if (
                ck["species"],
                ck["length_bp"],
                ck["seed"],
            ) != (source, LENGTH, seed):
                raise RuntimeError(
                    f"Checkpoint identity mismatch: {checkpoint}"
                )

            model = MicroPause(LENGTH)

            model.load_state_dict(
                ck["model_state_dict"],
                strict=True,
            )

            assert sum(
                p.numel()
                for p in model.parameters()
            ) == 129409

            # No target-species training or fine-tuning.
            scores = predict(model, x)

            ap = float(
                average_precision_score(y, scores)
            )

            auc = float(
                roc_auc_score(y, scores)
            )

            results.append({
                "source_species": source,
                "target_species": target,
                "model": MODEL_NAMES[source],
                "comparison": "cross_species",
                "length_bp": LENGTH,
                "seed": seed,
                "test_AUPRC": ap,
                "test_AUROC": auc,
                "test_rows": len(test),
                "test_positives": int(y.sum()),
                "test_negatives": int(len(y) - y.sum()),
            })

            predictions.append(pd.DataFrame({
                "source_species": source,
                "target_species": target,
                "model": MODEL_NAMES[source],
                "length_bp": LENGTH,
                "seed": seed,
                "pair_id": test["pair_id"],
                "label": y,
                "pause_probability": scores,
            }))

            print(
                f"TEST {source} -> {target} "
                f"seed={seed}: "
                f"AUPRC={ap:.6f} "
                f"AUROC={auc:.6f} "
                f"n={len(y)}",
                flush=True,
            )

    # ========================================================
    # 5. Save formal test results
    # ========================================================

    metrics = pd.DataFrame(results).sort_values(
        ["target_species", "comparison", "seed"]
    )

    pred = pd.concat(
        predictions,
        ignore_index=True,
    )

    assert len(metrics) == 12
    assert len(pred) == 110568

    if pred.duplicated([
        "source_species", "target_species",
        "seed", "pair_id", "label"
    ]).any():
        raise RuntimeError("Duplicate prediction records")

    metrics.to_csv(
        OUT / "figure4_test_metrics.tsv",
        sep="\t",
        index=False,
    )

    pred.to_csv(
        OUT / "figure4_cross_species_predictions.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )

    # ========================================================
    # 6. Descriptive summary
    # ========================================================

    print("\n===== Mean test performance =====")

    summary = metrics.groupby(
        ["target_species", "source_species", "comparison"]
    )[["test_AUPRC", "test_AUROC"]].agg(
        ["mean", "std"]
    )

    print(summary.round(6).to_string())

    print("\n===== Transfer performance loss =====")

    for target in SPECIES:
        subset = metrics.loc[
            metrics["target_species"].eq(target)
        ]

        within = subset.loc[
            subset["comparison"].eq("within_species")
        ]

        cross = subset.loc[
            subset["comparison"].eq("cross_species")
        ]

        for metric in ("test_AUPRC", "test_AUROC"):
            w = within[metric].mean()
            c = cross[metric].mean()

            print(
                f"{target:6s} {metric:11s} "
                f"within={w:.6f} "
                f"cross={c:.6f} "
                f"loss={w-c:+.6f}"
            )

    print("\nMetric records:", len(metrics))
    print("New cross-species prediction records:", len(pred))
    print("FIGURE 4 TEST EVALUATION: PASS", flush=True)


if __name__ == "__main__":
    main()
