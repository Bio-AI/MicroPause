#!/usr/bin/env python3
"""Train one MicroPause model using train/validation only."""

import argparse
import csv
import gzip
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "12_figure2_micropause_prediction"

SOURCES = {
    "ecoli": WORK / "01_cleaned_datasets/ecoli_matched_201bp_cleaned.tsv.gz",
    "bsub": WORK / "01_cleaned_datasets/bsub_matched_201bp_cleaned.tsv.gz",
}

OUTROOT = WORK / "02_training_results"

BASE = np.full(256, -1, dtype=np.int16)
for i, b in enumerate("ACGT"):
    BASE[ord(b)] = i


class MicroPause(nn.Module):

    def __init__(self, length):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(4, 128, kernel_size=8),
            nn.ReLU(),

            nn.Conv1d(128, 64, kernel_size=4),
            nn.ReLU(),

            nn.BatchNorm1d(64),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(0.4),
        )

        flattened = 64 * ((length - 10) // 2)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened, 32),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.classifier(
            self.features(x)
        ).squeeze(1)


def encode(sequences, length):

    n = len(sequences)
    start = (201 - length) // 2

    data = "".join(sequences).encode("ascii")

    bases = np.frombuffer(
        data, dtype=np.uint8
    ).reshape(n, 201)

    codes = BASE[
        bases[:, start:start + length]
    ]

    if np.any(codes < 0):
        raise ValueError("Non-ACGT base encountered")

    x = np.eye(4, dtype=np.float32)[codes]

    return np.ascontiguousarray(
        x.transpose(0, 2, 1)
    )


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

    if not df["split"].isin(
        ["train", "val", "test"]
    ).all():
        raise ValueError("Invalid split")

    if not df["label"].isin([0, 1]).all():
        raise ValueError("Invalid labels")

    if not df["sequence_201bp"].str.fullmatch(
        "[ACGT]{201}"
    ).all():
        raise ValueError("Invalid 201bp sequences")

    # Test data must not enter model selection.
    out = {}

    for split in ("train", "val"):

        part = df.loc[
            df["split"].eq(split)
        ].reset_index(drop=True)

        counts = part["label"].value_counts()

        if (
            part.empty
            or counts.get(0, 0) != counts.get(1, 0)
        ):
            raise ValueError(
                f"{split}: class imbalance or empty"
            )

        out[split] = part

    test_rows = int(
        df["split"].eq("test").sum()
    )

    return out, test_rows


@torch.no_grad()
def validate(model, loader, loss_fn):

    model.eval()

    losses = []
    labels = []
    probabilities = []

    for x, y in loader:

        logits = model(x)

        losses.append((
            float(loss_fn(logits, y)) * len(y),
            len(y),
        ))

        labels.append(y.numpy())

        probabilities.append(
            torch.sigmoid(logits).numpy()
        )

    yy = np.concatenate(labels)
    pp = np.concatenate(probabilities)

    loss = (
        sum(a for a, _ in losses)
        / sum(n for _, n in losses)
    )

    auprc = average_precision_score(yy, pp)
    auroc = roc_auc_score(yy, pp)

    return (
        float(loss),
        float(auprc),
        float(auroc),
        yy,
        pp,
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--species",
        choices=sorted(SOURCES),
        required=True,
    )

    parser.add_argument(
        "--length",
        type=int,
        choices=(51, 101, 201),
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=(1, 2, 3),
        required=True,
    )

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    threads = int(
        os.environ.get(
            "SLURM_CPUS_PER_TASK", "4"
        )
    )

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)

    source = SOURCES[args.species]

    if not source.is_file():
        raise FileNotFoundError(source)

    parts, ignored_test_rows = load_data(source)

    x_train = encode(
        parts["train"]["sequence_201bp"].tolist(),
        args.length,
    )

    y_train = parts["train"][
        "label"
    ].to_numpy(dtype=np.float32)

    x_val = encode(
        parts["val"]["sequence_201bp"].tolist(),
        args.length,
    )

    y_val = parts["val"][
        "label"
    ].to_numpy(dtype=np.float32)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_train),
            torch.from_numpy(y_train),
        ),
        batch_size=256,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(
            args.seed
        ),
    )

    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_val),
            torch.from_numpy(y_val),
        ),
        batch_size=1024,
        shuffle=False,
        num_workers=0,
    )

    model = MicroPause(args.length)

    loss_fn = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
    )

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    expected = {
        51: 78209,
        101: 129409,
        201: 231809,
    }[args.length]

    assert parameters == expected, (
        parameters, expected
    )

    outdir = (
        OUTROOT
        / f"{args.species}_L{args.length}_seed{args.seed}"
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"Species={args.species} "
        f"Length={args.length} "
        f"Seed={args.seed} "
        f"Parameters={parameters}",
        flush=True,
    )

    print(
        f"Train={len(y_train)} "
        f"Validation={len(y_val)} "
        f"Test rows untouched={ignored_test_rows}",
        flush=True,
    )

    best_ap = float("-inf")
    best_epoch = 0
    wait = 0

    history = []
    best_metrics = None

    for epoch in range(1, 51):

        model.train()

        train_loss = 0.0
        train_count = 0

        for x, y in train_loader:

            optimizer.zero_grad(set_to_none=True)

            pred = model(x)
            loss = loss_fn(pred, y)

            loss.backward()
            optimizer.step()

            train_loss += (
                float(loss.item()) * len(y)
            )

            train_count += len(y)

        val_loss, val_ap, val_auc, yy, pp = (
            validate(
                model,
                val_loader,
                loss_fn,
            )
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss / train_count,
            "val_loss": val_loss,
            "val_AUPRC": val_ap,
            "val_AUROC": val_auc,
        })

        print(
            f"Epoch {epoch:02d}: "
            f"train_loss={train_loss/train_count:.5f} "
            f"val_loss={val_loss:.5f} "
            f"val_AUPRC={val_ap:.5f} "
            f"val_AUROC={val_auc:.5f}",
            flush=True,
        )

        if val_ap > best_ap:

            best_ap = val_ap
            best_epoch = epoch
            wait = 0

            best_metrics = (
                val_loss,
                val_ap,
                val_auc,
            )

            torch.save({
                "model_state_dict": model.state_dict(),
                "species": args.species,
                "length_bp": args.length,
                "seed": args.seed,
                "best_epoch": epoch,
                "parameter_count": parameters,
            }, outdir / "best_model.pt")

            with gzip.open(
                outdir / "best_validation_predictions.tsv.gz",
                "wt",
            ) as f:

                writer = csv.writer(
                    f,
                    delimiter="\t",
                    lineterminator="\n",
                )

                writer.writerow([
                    "pair_id",
                    "label",
                    "pause_probability",
                ])

                for pid, label, prob in zip(
                    parts["val"]["pair_id"],
                    yy,
                    pp,
                ):
                    writer.writerow([
                        pid,
                        int(label),
                        f"{prob:.9f}",
                    ])

        else:

            wait += 1

            if wait >= 10:
                print(
                    f"Early stopping at epoch {epoch}",
                    flush=True,
                )
                break

    pd.DataFrame(history).to_csv(
        outdir / "training_history.tsv",
        sep="\t",
        index=False,
    )

    with (
        outdir / "validation_metrics.tsv"
    ).open("w", newline="") as f:

        writer = csv.writer(
            f,
            delimiter="\t",
            lineterminator="\n",
        )

        writer.writerow([
            "species",
            "length_bp",
            "seed",
            "best_epoch",
            "epochs_run",
            "validation_AUPRC",
            "validation_AUROC",
            "validation_loss",
            "train_rows",
            "validation_rows",
            "test_rows_held_out",
            "trainable_parameters",
        ])

        writer.writerow([
            args.species,
            args.length,
            args.seed,
            best_epoch,
            len(history),
            f"{best_metrics[1]:.8f}",
            f"{best_metrics[2]:.8f}",
            f"{best_metrics[0]:.8f}",
            len(y_train),
            len(y_val),
            ignored_test_rows,
            parameters,
        ])

    print(
        f"PASS: saved {outdir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
