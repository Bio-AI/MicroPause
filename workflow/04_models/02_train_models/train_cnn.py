#!/usr/bin/env python3
"""Train the formal 201-bp one-hot sequence CNN on one frozen species split."""

import argparse
import csv
import hashlib
import json
import os
import platform
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset


SPECIES = {"ecoli": {"rows": 69726, "splits": {"train": 49065, "val": 10196, "test": 10465}}, "bsubtilis": {"rows": 44150, "splits": {"train": 31005, "val": 6594, "test": 6551}}}
BASE_TO_INDEX = np.full(256, 4, dtype=np.int8)
BASE_TO_INDEX[ord("A")] = 0
BASE_TO_INDEX[ord("C")] = 1
BASE_TO_INDEX[ord("G")] = 2
BASE_TO_INDEX[ord("T")] = 3


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def write_table(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, sep="\t", index=False)
    os.replace(temporary, path)


def set_seed(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def encode_sequences(sequences: list[str]) -> np.ndarray:
    encoded = np.zeros((len(sequences), 4, 201), dtype=np.float32)
    for row, sequence in enumerate(sequences):
        sequence = sequence.upper()
        if len(sequence) != 201:
            raise RuntimeError("All CNN sequences must be 201 bp")
        for position, base in enumerate(sequence.encode()):
            index = BASE_TO_INDEX[base]
            if index < 4:
                encoded[row, index, position] = 1.0
    return encoded


class SequenceDataset(Dataset):
    def __init__(self, x, y, indices):
        self.x, self.y = x, y
        self.indices = torch.as_tensor(indices, dtype=torch.long)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = self.indices[index]
        return self.x[row], self.y[row]


class SimpleCNN201(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv1d(4, 128, 8), nn.ReLU(), nn.Conv1d(128, 64, 4), nn.ReLU(), nn.BatchNorm1d(64), nn.MaxPool1d(2), nn.Dropout(0.4))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(64 * 95, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 2))

    def forward(self, x):
        return self.classifier(self.features(x))


def loader(dataset, batch_size: int, shuffle: bool, seed: int | None = None):
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator, num_workers=0, pin_memory=torch.cuda.is_available())


def evaluate(model, dataset, device, criterion=None):
    model.eval()
    labels, scores, losses = [], [], []
    with torch.no_grad():
        for x_batch, y_batch in loader(dataset, 128, False):
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            logits = model(x_batch)
            if criterion is not None:
                losses.append(float(criterion(logits, y_batch).item()))
            labels.append(y_batch.cpu().numpy())
            scores.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(labels), np.concatenate(scores), float(np.mean(losses)) if losses else np.nan


def metric_row(name, y, score):
    predicted = (score >= 0.5).astype(np.int8)
    return {"split": name, "n": int(len(y)), "positive": int((y == 1).sum()), "negative": int((y == 0).sum()), "auroc": float(roc_auc_score(y, score)), "auprc": float(average_precision_score(y, score)), "accuracy_0.5": float(accuracy_score(y, predicted)), "f1_0.5": float(f1_score(y, predicted))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=sorted(SPECIES), required=True)
    parser.add_argument("--input", type=Path, required=True, help="Frozen strict500 TSV")
    parser.add_argument("--freeze-manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 1, 2), required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    if args.outdir.exists():
        raise RuntimeError(f"Refusing to overwrite output: {args.outdir}")
    if not args.input.is_file() or not args.freeze_manifest.is_file() or args.input.is_symlink() or args.freeze_manifest.is_symlink():
        raise RuntimeError("Frozen input or manifest is missing or invalid")
    with args.freeze_manifest.open() as handle:
        manifest = json.load(handle)
    input_hash = sha256_file(args.input)
    if input_hash not in manifest.get("frozen_files", {}).values():
        raise RuntimeError("Frozen input hash is not recorded in its manifest")
    frame = pd.read_csv(args.input, sep="\t", low_memory=False)
    required = {"window_id", "sequence", "y_binary", "split", "chrom", "start", "end", "center_1based", "genomic_block_id"}
    if not required.issubset(frame.columns) or frame["window_id"].duplicated().any():
        raise RuntimeError("Frozen CNN table has missing fields or duplicate window IDs")
    expected = SPECIES[args.species]
    if len(frame) != expected["rows"] or dict(Counter(frame["split"].astype(str))) != expected["splits"]:
        raise RuntimeError("Frozen CNN rows or split counts differ from the formal design")
    if not set(frame["y_binary"].unique()).issubset({0, 1}):
        raise RuntimeError("CNN labels are invalid")
    args.outdir.mkdir(parents=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(encode_sequences(frame["sequence"].astype(str).tolist()))
    y = torch.as_tensor(frame["y_binary"].astype(np.int64).to_numpy(), dtype=torch.long)
    split = frame["split"].astype(str).to_numpy()
    indices = {name: np.flatnonzero(split == name) for name in ("train", "val", "test")}
    datasets = {name: SequenceDataset(x, y, rows) for name, rows in indices.items()}
    counts = np.bincount(y[torch.as_tensor(indices["train"])].numpy(), minlength=2)
    weights = counts.sum() / (2.0 * counts)
    model = SimpleCNN201().to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.as_tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=0.0)
    history, best_auc, best_epoch, stale_epochs = [], -np.inf, None, 0
    checkpoint = args.outdir / "best_model.pt"
    for epoch in range(1, 51):
        model.train()
        losses = []
        for x_batch, y_batch in loader(datasets["train"], 128, True, args.seed + epoch):
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        val_y, val_score, val_loss = evaluate(model, datasets["val"], device, criterion)
        val_auc, val_pr = float(roc_auc_score(val_y, val_score)), float(average_precision_score(val_y, val_score))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss, "val_auroc": val_auc, "val_auprc": val_pr})
        write_table(args.outdir / "training_history.tsv", pd.DataFrame(history))
        if val_auc > best_auc:
            best_auc, best_epoch, stale_epochs = val_auc, epoch, 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val_auroc": val_auc, "val_auprc": val_pr, "seed": args.seed}, checkpoint)
        else:
            stale_epochs += 1
        if stale_epochs >= 8:
            break
    best = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    scores, rows = {}, []
    for name in ("train", "val", "test"):
        labels, score, _ = evaluate(model, datasets[name], device)
        scores[name] = score
        rows.append(metric_row(name, labels, score))
    write_table(args.outdir / "metrics.tsv", pd.DataFrame(rows))
    predictions = frame[["window_id", "split", "y_binary", "chrom", "start", "end", "center_1based", "genomic_block_id"]].copy()
    all_scores = np.full(len(frame), np.nan)
    for name in scores:
        all_scores[indices[name]] = scores[name]
    predictions["cnn_score"] = all_scores
    write_table(args.outdir / "predictions_all_splits.tsv", predictions)
    write_json(args.outdir / "run_metadata.json", {"status": "PASS", "species": args.species, "seed": args.seed, "device": str(device), "input": str(args.input.resolve()), "input_sha256": input_hash, "strict_rows": len(frame), "architecture": "Conv1d(4,128,k8)-Conv1d(128,64,k4)-BatchNorm-MaxPool-Dropout-Linear(32)", "batch_size": 128, "learning_rate": 0.0003, "max_epochs": 50, "early_stopping_metric": "validation_auroc", "best_epoch": int(best_epoch), "test_used_for_training_or_selection": False, "python_platform": platform.platform(), "torch_version": torch.__version__})
    (args.outdir / "TRAINING_COMPLETE").write_text("TRAINING_COMPLETE=PASS\n")
    print("TRAINING_COMPLETE=PASS")
    for row in rows:
        print(f"METRIC\t{row['split']}\tauroc={row['auroc']:.6f}\tauprc={row['auprc']:.6f}")


if __name__ == "__main__":
    main()
