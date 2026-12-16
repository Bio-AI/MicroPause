#!/usr/bin/env python3
"""Train MicroPause+68 HC using only 101-bp train/validation sequences."""

import argparse
import csv
import gzip
import os
import random
import runpy
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = (Path(__file__).resolve().parents[2] / '12_figure2_micropause_prediction')
SOURCE = {
    "ecoli": ROOT / "01_cleaned_datasets/ecoli_matched_201bp_cleaned.tsv.gz",
    "bsub": ROOT / "01_cleaned_datasets/bsub_matched_201bp_cleaned.tsv.gz",
}
OUTROOT = ROOT / "06_figure2c_feature_ablation"
BASELINE = ROOT / "02_training_results"
LENGTH = 101
BASES = "ACGT"

KMER_NAMES = ["".join(b) for b in product(BASES, repeat=3)]
HC_NAMES = (
    ["hc_gc_fraction", "hc_shannon_entropy_bits",
     "hc_max_homopolymer_fraction"]
    + ["hc_3mer_" + k for k in KMER_NAMES]
    + ["hc_dna_stack_mean_dG37_kcal_per_mol"]
)
assert len(HC_NAMES) == 68

# DNA/DNA NN3 stacking parameters at 37 C.
# These are NOT RNA/DNA hybrid energies.
STEPS = (
    ("AA", "TT", -7.9, -22.2),
    ("AT", None, -7.2, -20.4),
    ("TA", None, -7.2, -21.3),
    ("CA", "TG", -8.5, -22.7),
    ("GT", "AC", -8.4, -22.4),
    ("CT", "AG", -7.8, -21.0),
    ("GA", "TC", -8.2, -22.2),
    ("CG", None, -10.6, -27.2),
    ("GC", None, -9.8, -24.4),
    ("GG", "CC", -8.0, -19.9),
)

LOOKUP = np.full(256, -1, dtype=np.int16)
for i, b in enumerate(BASES):
    LOOKUP[ord(b)] = i

DG = np.full(16, np.nan, dtype=np.float64)
for dinuc, revcomp, dh, ds in STEPS:
    val = dh - 310.15 * ds / 1000.0
    for k in (dinuc, revcomp):
        if k:
            DG[BASES.index(k[0]) * 4 + BASES.index(k[1])] = val
assert np.isfinite(DG).all()


def make_hc(sequences):
    """Compute 68 deterministic features from centered 101-bp DNA."""
    n = len(sequences)
    arr = np.frombuffer(
        "".join(sequences).encode("ascii"),
        dtype=np.uint8
    )
    codes = LOOKUP[arr.reshape(n, 201)[:, 50:151]]

    if np.any(codes < 0) or codes.shape != (n, LENGTH):
        raise ValueError("Invalid centered 101-bp DNA")

    counts = np.stack(
        [(codes == k).sum(axis=1) for k in range(4)],
        axis=1
    )
    fractions = counts / LENGTH

    gc = fractions[:, 1] + fractions[:, 2]
    entropy = -(
        fractions * np.log2(np.where(fractions > 0, fractions, 1))
    ).sum(axis=1)

    run = np.ones(n, dtype=np.int16)
    longest = np.ones(n, dtype=np.int16)

    for i in range(1, LENGTH):
        run = np.where(
            codes[:, i] == codes[:, i - 1],
            run + 1,
            1
        )
        longest = np.maximum(longest, run)

    homopolymer = longest / LENGTH

    tri = (
        codes[:, :-2] * 16
        + codes[:, 1:-1] * 4
        + codes[:, 2:]
    )

    frequencies = np.zeros((n, 64), dtype=np.float32)
    row_indices = np.arange(n)

    for i in range(LENGTH - 2):
        frequencies[row_indices, tri[:, i]] += 1.0 / (LENGTH - 2)

    mean_stack = DG[
        codes[:, :-1] * 4 + codes[:, 1:]
    ].mean(axis=1)

    features = np.column_stack((
        gc, entropy, homopolymer,
        frequencies, mean_stack
    ))

    if features.shape != (n, 68) or not np.isfinite(features).all():
        raise ValueError("Invalid handcrafted features")

    if not np.allclose(
        frequencies.sum(axis=1), 1.0, atol=1e-5
    ):
        raise ValueError("3-mer frequencies do not sum to 1")

    return features.astype(np.float32)


def load_base_functions():
    """Reuse the actual, unchanged MicroPause training architecture."""
    module = runpy.run_path(
        str(ROOT / "00_scripts/02_train_micropause.py")
    )
    return (
        module["MicroPause"],
        module["encode"],
        module["load_data"],
    )


class MicroPauseHC(nn.Module):
    def __init__(self, base_cls):
        super().__init__()

        base = base_cls(LENGTH)
        self.features = base.features

        # Keep Flatten -> Dense(32) -> LeakyReLU -> Dropout.
        self.classifier = nn.Sequential(
            *list(base.classifier.children())[:-1]
        )

        # Only the final classifier receives 68 additional HC values.
        self.output = nn.Linear(32 + 68, 1)

    def forward(self, dna, hc):
        hidden = self.classifier(self.features(dna))
        combined = torch.cat((hidden, hc), dim=1)
        return self.output(combined).squeeze(1)


@torch.no_grad()
def validate(model, loader, loss_fn):
    model.eval()
    all_y, all_p = [], []
    loss_sum = 0.0
    total = 0

    for dna, hc, y in loader:
        logits = model(dna, hc)
        loss_sum += float(loss_fn(logits, y)) * len(y)
        total += len(y)
        all_y.append(y.numpy())
        all_p.append(torch.sigmoid(logits).numpy())

    y = np.concatenate(all_y)
    probs = np.concatenate(all_p)

    return (
        loss_sum / total,
        float(average_precision_score(y, probs)),
        float(roc_auc_score(y, probs)),
        y,
        probs,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--species", required=True, choices=("ecoli", "bsub")
    )
    parser.add_argument(
        "--seed", required=True, type=int, choices=(1, 2, 3)
    )
    args = parser.parse_args()

    outdir = OUTROOT / f"{args.species}_L101_seed{args.seed}"
    if outdir.exists():
        raise FileExistsError(
            f"Existing result directory: {outdir}"
        )

    raw_checkpoint = (
        BASELINE / f"{args.species}_L101_seed{args.seed}"
        / "best_model.pt"
    )
    if not raw_checkpoint.is_file():
        raise FileNotFoundError(
            f"Raw MicroPause baseline missing: {raw_checkpoint}"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    torch.set_num_threads(
        int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    )
    torch.set_num_interop_threads(1)

    BaseClass, dna_encode, load_data = load_base_functions()
    parts, ignored_test_rows = load_data(SOURCE[args.species])

    x_train = dna_encode(
        parts["train"]["sequence_201bp"].tolist(), LENGTH
    )
    x_val = dna_encode(
        parts["val"]["sequence_201bp"].tolist(), LENGTH
    )

    assert x_train.shape[1:] == x_val.shape[1:] == (4, 101)

    raw_train_hc = make_hc(
        parts["train"]["sequence_201bp"].tolist()
    )
    raw_val_hc = make_hc(
        parts["val"]["sequence_201bp"].tolist()
    )

    # Fit the HC scaler on TRAIN only.
    scaler = StandardScaler()
    hc_train = scaler.fit_transform(raw_train_hc).astype(np.float32)
    hc_val = scaler.transform(raw_val_hc).astype(np.float32)

    assert np.isfinite(hc_train).all()
    assert np.isfinite(hc_val).all()

    y_train = parts["train"]["label"].to_numpy(dtype=np.float32)
    y_val = parts["val"]["label"].to_numpy(dtype=np.float32)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_train),
            torch.from_numpy(hc_train),
            torch.from_numpy(y_train),
        ),
        batch_size=256,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(args.seed),
    )

    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_val),
            torch.from_numpy(hc_val),
            torch.from_numpy(y_val),
        ),
        batch_size=1024,
        shuffle=False,
        num_workers=0,
    )

    model = MicroPauseHC(BaseClass)
    parameters = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    # Original 101-bp model: 129409 parameters.
    # Adding 68 final-layer inputs adds exactly 68 parameters.
    assert parameters == 129477, parameters

    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    outdir.mkdir(parents=True, exist_ok=False)

    print(
        f"Species={args.species} Length=101 Seed={args.seed} "
        f"HC=68 Parameters={parameters}",
        flush=True,
    )
    print(
        f"Train={len(y_train)} Validation={len(y_val)} "
        f"Test held out={ignored_test_rows}",
        flush=True,
    )

    best_ap = float("-inf")
    best_epoch = 0
    wait = 0
    history = []
    best_metrics = None

    for epoch in range(1, 51):
        model.train()
        loss_sum = 0.0
        num_train = 0

        for dna, hc, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(dna, hc), y)
            loss.backward()
            optimizer.step()

            loss_sum += float(loss.item()) * len(y)
            num_train += len(y)

        val_loss, val_ap, val_auc, yy, pp = validate(
            model, val_loader, loss_fn
        )

        history.append({
            "epoch": epoch,
            "train_loss": loss_sum / num_train,
            "val_loss": val_loss,
            "val_AUPRC": val_ap,
            "val_AUROC": val_auc,
        })

        print(
            f"Epoch {epoch:02d}: "
            f"train_loss={loss_sum/num_train:.5f} "
            f"val_loss={val_loss:.5f} "
            f"val_AUPRC={val_ap:.5f} "
            f"val_AUROC={val_auc:.5f}",
            flush=True,
        )

        if val_ap > best_ap:
            best_ap = val_ap
            best_epoch = epoch
            wait = 0
            best_metrics = (val_loss, val_ap, val_auc)

            torch.save({
                "model_state_dict": model.state_dict(),
                "species": args.species,
                "length_bp": LENGTH,
                "seed": args.seed,
                "best_epoch": epoch,
                "parameter_count": parameters,
                "hc_feature_names": HC_NAMES,
                "hc_scaler_mean": scaler.mean_.tolist(),
                "hc_scaler_scale": scaler.scale_.tolist(),
                "hc_feature_definition": (
                    "101bp: GC, entropy, max homopolymer, "
                    "64 overlapping 3mers, mean DNA/DNA NN3 dG37"
                ),
            }, outdir / "best_model.pt")

            with gzip.open(
                outdir / "best_validation_predictions.tsv.gz", "wt"
            ) as f:
                writer = csv.writer(
                    f, delimiter="\t", lineterminator="\n"
                )
                writer.writerow([
                    "pair_id", "label", "pause_probability"
                ])
                writer.writerows(
                    (pid, int(label), f"{prob:.9f}")
                    for pid, label, prob in zip(
                        parts["val"]["pair_id"], yy, pp
                    )
                )
        else:
            wait += 1
            if wait >= 10:
                print(
                    f"Early stopping at epoch {epoch}", flush=True
                )
                break

    pd.DataFrame(history).to_csv(
        outdir / "training_history.tsv",
        sep="\t", index=False,
    )

    pd.DataFrame([{
        "species": args.species,
        "length_bp": LENGTH,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "validation_AUPRC": best_metrics[1],
        "validation_AUROC": best_metrics[2],
        "validation_loss": best_metrics[0],
        "train_rows": len(y_train),
        "validation_rows": len(y_val),
        "test_rows_held_out": ignored_test_rows,
        "trainable_parameters": parameters,
        "handcrafted_features": 68,
    }]).to_csv(
        outdir / "validation_metrics.tsv",
        sep="\t", index=False,
    )

    print(f"PASS: saved {outdir}", flush=True)


if __name__ == "__main__":
    main()
