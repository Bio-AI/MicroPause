#!/usr/bin/env python3
"""Train length-matched logistic regression for MicroPause benchmarking."""

import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    log_loss,
)


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "12_figure2_micropause_prediction"

SOURCES = {
    "ecoli": WORK / "01_cleaned_datasets/ecoli_matched_201bp_cleaned.tsv.gz",
    "bsub": WORK / "01_cleaned_datasets/bsub_matched_201bp_cleaned.tsv.gz",
}

RESULTS = WORK / "03_logistic_regression_results"

LENGTHS = (51, 101, 201)
C_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)

BASE_LOOKUP = np.full(256, -1, dtype=np.int16)

for idx, base in enumerate("ACGT"):
    BASE_LOOKUP[ord(base)] = idx


def encode_sequences(sequences, length):
    """Sparse one-hot representation: n samples x (4 * L)."""

    n = len(sequences)
    start = (201 - length) // 2

    raw = "".join(sequences).encode("ascii")

    bases = np.frombuffer(
        raw,
        dtype=np.uint8,
    ).reshape(n, 201)

    codes = BASE_LOOKUP[
        bases[:, start:start + length]
    ]

    if np.any(codes < 0):
        raise ValueError("Invalid nucleotide in dataset")

    rows = np.repeat(
        np.arange(n, dtype=np.int32),
        length,
    )

    positions = np.tile(
        np.arange(length, dtype=np.int32),
        n,
    )

    columns = (
        codes.reshape(-1).astype(np.int32) * length
        + positions
    )

    X = csr_matrix(
        (
            np.ones(n * length, dtype=np.float32),
            (rows, columns),
        ),
        shape=(n, 4 * length),
        dtype=np.float32,
    )

    assert X.shape == (n, 4 * length)
    assert X.nnz == n * length

    return X


def load_data(path):
    df = pd.read_csv(
        path,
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

    assert set(df["split"]) == {"train", "val", "test"}
    assert set(df["label"]) == {0, 1}
    assert df["sequence_201bp"].str.fullmatch("[ACGT]{201}").all()

    pair_qc = df.groupby("pair_id").agg(
        n=("label", "size"),
        nsplit=("split", "nunique"),
        positive=("label", "sum"),
    )

    assert (
        (pair_qc["n"] == 2)
        & (pair_qc["nsplit"] == 1)
        & (pair_qc["positive"] == 1)
    ).all()

    result = {}

    for split in ("train", "val"):
        part = df.loc[
            df["split"] == split
        ].reset_index(drop=True)

        counts = part["label"].value_counts()

        assert counts.get(0, 0) == counts.get(1, 0)
        assert not part.empty

        result[split] = part

    test_rows = int((df["split"] == "test").sum())

    return result, test_rows


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--species",
        choices=("ecoli", "bsub"),
        required=True,
    )

    parser.add_argument(
        "--length",
        type=int,
        choices=LENGTHS,
        required=True,
    )

    args = parser.parse_args()

    source = SOURCES[args.species]

    outdir = (
        RESULTS
        / f"{args.species}_L{args.length}"
    )

    data, test_rows = load_data(source)

    X_train = encode_sequences(
        data["train"]["sequence_201bp"].tolist(),
        args.length,
    )

    X_val = encode_sequences(
        data["val"]["sequence_201bp"].tolist(),
        args.length,
    )

    y_train = data["train"]["label"].to_numpy()
    y_val = data["val"]["label"].to_numpy()

    print(
        f"Species={args.species} Length={args.length} "
        f"Train={len(y_train)} Validation={len(y_val)} "
        f"Test_held_out={test_rows} "
        f"Features={X_train.shape[1]}",
        flush=True,
    )

    best_ap = float("-inf")
    best_model = None
    best_C = None
    metric_rows = []

    for C in C_GRID:
        model = LogisticRegression(
            solver="liblinear",
            penalty="l2",
            C=C,
            fit_intercept=True,
            max_iter=5000,
            tol=1e-4,
            class_weight=None,
            random_state=1,
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter(
                "always",
                ConvergenceWarning,
            )
            model.fit(X_train, y_train)

        if any(
            issubclass(w.category, ConvergenceWarning)
            for w in caught
        ):
            raise RuntimeError(
                f"LR did not converge: C={C}"
            )

        probs = model.predict_proba(X_val)[:, 1]

        ap = float(average_precision_score(y_val, probs))
        auc = float(roc_auc_score(y_val, probs))
        loss = float(log_loss(y_val, probs))

        print(
            f"C={C:g} "
            f"val_AUPRC={ap:.6f} "
            f"val_AUROC={auc:.6f} "
            f"val_loss={loss:.6f}",
            flush=True,
        )

        metric_rows.append({
            "species": args.species,
            "length_bp": args.length,
            "C": C,
            "validation_AUPRC": ap,
            "validation_AUROC": auc,
            "validation_loss": loss,
            "iterations": int(model.n_iter_.max()),
            "train_rows": len(y_train),
            "validation_rows": len(y_val),
            "test_rows_held_out": test_rows,
            "features": X_train.shape[1],
        })

        # In a tie, retain the first (smaller C).
        if ap > best_ap + 1e-12:
            best_ap = ap
            best_C = C
            best_model = model

    assert best_model is not None

    for row in metric_rows:
        row["selected"] = int(row["C"] == best_C)

    RESULTS.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=False, exist_ok=True)

    pd.DataFrame(metric_rows).to_csv(
        outdir / "validation_metrics.tsv",
        sep="\t",
        index=False,
    )

    joblib.dump(
        {
            "model": best_model,
            "species": args.species,
            "length_bp": args.length,
            "C": best_C,
            "encoding": "ACGT_base_major_4xL",
            "window_start": (201 - args.length) // 2,
        },
        outdir / "best_model.joblib",
        compress=3,
    )

    print(
        f"BEST C={best_C:g} "
        f"Validation AUPRC={best_ap:.6f}",
        flush=True,
    )
    print(f"PASS: saved {outdir}", flush=True)


if __name__ == "__main__":
    main()
