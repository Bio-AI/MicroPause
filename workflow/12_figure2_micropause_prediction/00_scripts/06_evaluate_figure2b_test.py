#!/usr/bin/env python3
"""Evaluate frozen MicroPause and LR models on held-out test sets."""

import csv
import gzip
import os
import runpy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "12_figure2_micropause_prediction"

DATA = WORK / "01_cleaned_datasets"
CNN_RESULTS = WORK / "02_training_results"
LR_RESULTS = WORK / "03_logistic_regression_results"
OUT = WORK / "04_figure2b_test_evaluation"

LENGTHS = (51, 101, 201)
SPECIES = ("ecoli", "bsub")
SEEDS = (1, 2, 3)

SOURCES = {
    "ecoli": DATA / "ecoli_matched_201bp_cleaned.tsv.gz",
    "bsub": DATA / "bsub_matched_201bp_cleaned.tsv.gz",
}

EXPECTED_TEST_PAIRS = {
    "ecoli": 14294,
    "bsub": 4134,
}

cnn_module = runpy.run_path(
    str(WORK / "00_scripts/02_train_micropause.py")
)

lr_module = runpy.run_path(
    str(WORK / "00_scripts/04_train_logistic_regression.py")
)

MicroPause = cnn_module["MicroPause"]
cnn_encode = cnn_module["encode"]
lr_encode = lr_module["encode_sequences"]

torch.set_num_threads(
    int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
)


def preflight():
    """Verify all 24 frozen models before opening the test data."""

    for species in SPECIES:
        for length in LENGTHS:

            lr_dir = LR_RESULTS / f"{species}_L{length}"

            metrics = pd.read_csv(
                lr_dir / "validation_metrics.tsv",
                sep="\t",
            )

            selected = metrics.loc[metrics["selected"] == 1]
            assert len(selected) == 1

            bundle = joblib.load(lr_dir / "best_model.joblib")

            assert bundle["species"] == species
            assert bundle["length_bp"] == length
            assert np.isclose(
                bundle["C"],
                float(selected.iloc[0]["C"]),
            )
            assert bundle["model"].n_features_in_ == 4 * length

            for seed in SEEDS:
                ckpt = (
                    CNN_RESULTS
                    / f"{species}_L{length}_seed{seed}"
                    / "best_model.pt"
                )
                assert ckpt.is_file() and ckpt.stat().st_size > 0

    print("PREFLIGHT PASS: 6 LR + 18 MicroPause models", flush=True)


def get_test_data(species):

    df = pd.read_csv(
        SOURCES[species],
        sep="\t",
        compression="gzip",
        usecols=[
            "pair_id",
            "split",
            "label",
            "sequence_201bp",
        ],
        dtype={
            "pair_id": str,
            "split": str,
            "label": "int8",
            "sequence_201bp": str,
        },
    )

    test = df.loc[
        df["split"] == "test"
    ].reset_index(drop=True)

    assert len(test) == 2 * EXPECTED_TEST_PAIRS[species]
    assert int(test["label"].sum()) == EXPECTED_TEST_PAIRS[species]
    assert test["sequence_201bp"].str.fullmatch("[ACGT]{201}").all()

    pairs = test.groupby("pair_id")["label"].agg(["size", "sum"])

    assert len(pairs) == EXPECTED_TEST_PAIRS[species]
    assert ((pairs["size"] == 2) & (pairs["sum"] == 1)).all()

    return test


def cnn_predict(species, length, seed, sequences):

    path = (
        CNN_RESULTS
        / f"{species}_L{length}_seed{seed}"
        / "best_model.pt"
    )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["species"] == species
    assert checkpoint["length_bp"] == length
    assert checkpoint["seed"] == seed

    model = MicroPause(length)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    x = torch.from_numpy(cnn_encode(sequences, length))

    outputs = []

    with torch.inference_mode():
        for start in range(0, len(x), 1024):
            logits = model(x[start:start + 1024])
            outputs.append(
                torch.sigmoid(logits).numpy()
            )

    return np.concatenate(outputs)


def lr_predict(species, length, sequences):

    bundle = joblib.load(
        LR_RESULTS
        / f"{species}_L{length}"
        / "best_model.joblib"
    )

    x = lr_encode(sequences, length)

    return bundle["model"].predict_proba(x)[:, 1]


def main():

    preflight()

    metrics_path = OUT / "figure2b_test_metrics.tsv"
    predictions_path = OUT / "figure2b_test_predictions.tsv.gz"

    OUT.mkdir(parents=True, exist_ok=True)

    if metrics_path.exists() or predictions_path.exists():
        raise FileExistsError(
            "Formal test results already exist; refusing to overwrite."
        )

    tmp_metrics = OUT / "figure2b_test_metrics.tsv.part"
    tmp_predictions = OUT / "figure2b_test_predictions.tsv.gz.part"

    results = []

    try:
        with gzip.open(
            tmp_predictions, "wt", newline=""
        ) as handle:

            writer = csv.writer(
                handle,
                delimiter="\t",
                lineterminator="\n",
            )

            writer.writerow([
                "species",
                "length_bp",
                "model",
                "seed",
                "pair_id",
                "label",
                "pause_probability",
            ])

            for species in SPECIES:

                test = get_test_data(species)
                labels = test["label"].to_numpy()
                sequences = test["sequence_201bp"].tolist()
                pair_ids = test["pair_id"].tolist()

                for length in LENGTHS:

                    runs = [
                        ("LR", "NA",
                         lr_predict(species, length, sequences))
                    ]

                    for seed in SEEDS:
                        runs.append((
                            "MicroPause",
                            seed,
                            cnn_predict(
                                species, length, seed, sequences
                            ),
                        ))

                    for model_name, seed, probabilities in runs:

                        assert len(probabilities) == len(labels)
                        assert np.isfinite(probabilities).all()
                        assert (
                            (probabilities >= 0)
                            & (probabilities <= 1)
                        ).all()

                        ap = float(
                            average_precision_score(
                                labels, probabilities
                            )
                        )
                        auc = float(
                            roc_auc_score(
                                labels, probabilities
                            )
                        )

                        results.append({
                            "species": species,
                            "length_bp": length,
                            "model": model_name,
                            "seed": seed,
                            "test_AUPRC": ap,
                            "test_AUROC": auc,
                            "test_rows": len(labels),
                            "test_positives": int(labels.sum()),
                            "test_negatives": int(
                                len(labels) - labels.sum()
                            ),
                        })

                        writer.writerows(
                            (
                                species,
                                length,
                                model_name,
                                seed,
                                pid,
                                int(label),
                                f"{float(prob):.10g}",
                            )
                            for pid, label, prob in zip(
                                pair_ids, labels, probabilities
                            )
                        )

                        print(
                            f"{species} L={length} "
                            f"{model_name} seed={seed} "
                            f"AUPRC={ap:.6f} AUROC={auc:.6f}",
                            flush=True,
                        )

        summary = pd.DataFrame(results)
        assert len(summary) == 24

        summary.to_csv(
            tmp_metrics,
            sep="\t",
            index=False,
        )

        os.replace(tmp_predictions, predictions_path)
        os.replace(tmp_metrics, metrics_path)

    except Exception:
        tmp_metrics.unlink(missing_ok=True)
        tmp_predictions.unlink(missing_ok=True)
        raise

    print("\n===== FIGURE 2B TEST COMPARISON =====")

    for species in SPECIES:
        for length in LENGTHS:

            part = summary.loc[
                (summary["species"] == species)
                & (summary["length_bp"] == length)
            ]

            lr_ap = part.loc[
                part["model"] == "LR", "test_AUPRC"
            ].iloc[0]

            cnn_aps = part.loc[
                part["model"] == "MicroPause",
                "test_AUPRC",
            ]

            print(
                f"{species:5} {length:3} bp | "
                f"LR={lr_ap:.4f} | "
                f"MicroPause={cnn_aps.mean():.4f}"
                f" ± {cnn_aps.std(ddof=1):.4f} | "
                f"Delta={cnn_aps.mean() - lr_ap:+.4f}"
            )

    print("\nPASS: 24 frozen models evaluated on held-out test sets")
    print("Metrics:", metrics_path)
    print("Predictions:", predictions_path)


if __name__ == "__main__":
    main()
