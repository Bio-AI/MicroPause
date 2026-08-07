#!/usr/bin/env python3

import bisect
import hashlib
import json
import os
import platform
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset


BASE = Path("/data/szhao_data/03_Bacterial")
DATASET_DIR = (
    BASE
    / "results/model_input/shared_summit_201bp_stratified_all_negative_v1"
)
SPLIT_DIR = DATASET_DIR / "splits/block50kb_seed42"
SOURCE_SPLIT_TSV = (
    SPLIT_DIR
    / "ecoli_shared_summit_posneg201_matched.block50kb_seed42_split.tsv"
)
SOURCE_BLOCK_TSV = SPLIT_DIR / "genomic_block50kb_seed42_assignments.tsv"
RF_STRICT_DIR = (
    BASE
    / "results/model_rf/full_feature_rf_v2_dnashape_seed42_strict500"
)
RF_STRICT_PREDICTIONS = RF_STRICT_DIR / "predictions_all_splits.tsv"

FROZEN_DIR = DATASET_DIR / "splits/block50kb_seed42_strict500_frozen"
FROZEN_ROWS_TSV = FROZEN_DIR / "ecoli_posneg201.strict500_frozen.tsv"
FROZEN_IDS_TSV = FROZEN_DIR / "strict500_retained_window_ids.tsv"
FROZEN_BLOCK_TSV = (
    FROZEN_DIR / "genomic_block50kb_seed42_assignments.frozen.tsv"
)
FREEZE_QC_TSV = FROZEN_DIR / "freeze_qc.tsv"
FREEZE_MANIFEST_JSON = FROZEN_DIR / "freeze_manifest.json"

OUTDIR = BASE / "results/model_cnn/seqonly201_strict500_seed42_v1"

SEQUENCE_LENGTH = 201
SPLIT_SEED = 42
MODEL_SEED = 42
STRICT_DISTANCE_BP = 500
EXPECTED_SOURCE_ROWS = 70240
EXPECTED_KEPT_ROWS = 69726
EXPECTED_BLOCKS = 93
EXPECTED_BLOCK_COUNTS = {"train": 66, "val": 13, "test": 14}
EXPECTED_KEPT_COUNTS = {"train": 49065, "val": 10196, "test": 10465}

BATCH_SIZE = 128
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.0
MAX_EPOCHS = 50
PATIENCE = 8


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_dataframe(df, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, path)


def atomic_write_json(payload, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def atomic_torch_save(payload, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def set_seed(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def build_strict_keep_mask(df):
    split_values = df["split"].astype(str).to_numpy()
    centers = df["center_1based"].astype(np.int64).to_numpy()
    keep = np.ones(len(df), dtype=bool)
    split_names = ("train", "val", "test")
    centers_by_split = {
        split_name: np.sort(centers[split_values == split_name])
        for split_name in split_names
    }

    for split_name in split_names:
        row_idx = np.flatnonzero(split_values == split_name)
        current_centers = centers[row_idx]
        reject = np.zeros(len(row_idx), dtype=bool)
        for other_split in split_names:
            if other_split == split_name:
                continue
            other_centers = centers_by_split[other_split]
            insertion = np.searchsorted(other_centers, current_centers)

            right_ok = insertion < len(other_centers)
            right_dist = np.full(len(row_idx), np.iinfo(np.int64).max)
            right_dist[right_ok] = np.abs(
                current_centers[right_ok] - other_centers[insertion[right_ok]]
            )

            left_ok = insertion > 0
            left_dist = np.full(len(row_idx), np.iinfo(np.int64).max)
            left_dist[left_ok] = np.abs(
                current_centers[left_ok] - other_centers[insertion[left_ok] - 1]
            )
            reject |= (left_dist <= STRICT_DISTANCE_BP) | (
                right_dist <= STRICT_DISTANCE_BP
            )
        keep[row_idx] = ~reject
    return keep


def cross_split_min_distance(df):
    best = None
    best_pair = None
    split_names = ("train", "val", "test")
    by_split = {}
    for split_name in split_names:
        sub = df.loc[
            df["split"] == split_name,
            ["center_1based", "window_id"],
        ].sort_values("center_1based")
        by_split[split_name] = list(
            zip(
                sub["center_1based"].astype(int).tolist(),
                sub["window_id"].astype(str).tolist(),
            )
        )

    for i, left_split in enumerate(split_names):
        for right_split in split_names[i + 1 :]:
            left_items = by_split[left_split]
            right_items = by_split[right_split]
            right_centers = [item[0] for item in right_items]
            for left_center, left_id in left_items:
                pos = bisect.bisect_left(right_centers, left_center)
                for j in (pos - 1, pos):
                    if 0 <= j < len(right_items):
                        right_center, right_id = right_items[j]
                        distance = abs(left_center - right_center)
                        if best is None or distance < best:
                            best = distance
                            best_pair = {
                                "left_split": left_split,
                                "left_window_id": left_id,
                                "left_center": left_center,
                                "right_split": right_split,
                                "right_window_id": right_id,
                                "right_center": right_center,
                                "distance_bp": distance,
                            }
    return best, best_pair


def validate_and_freeze_dataset():
    for required in (
        SOURCE_SPLIT_TSV,
        SOURCE_BLOCK_TSV,
        RF_STRICT_PREDICTIONS,
    ):
        if not required.is_file():
            raise FileNotFoundError(required)

    source = pd.read_csv(SOURCE_SPLIT_TSV, sep="\t")
    blocks = pd.read_csv(SOURCE_BLOCK_TSV, sep="\t")
    rf_kept = pd.read_csv(
        RF_STRICT_PREDICTIONS,
        sep="\t",
        usecols=["row_index", "window_id", "split", "y_true"],
    )

    required_columns = {
        "window_id",
        "sequence",
        "y_binary",
        "chrom",
        "start",
        "end",
        "center_1based",
        "genomic_block_id",
        "split",
        "split_seed",
    }
    missing = sorted(required_columns - set(source.columns))
    if missing:
        raise RuntimeError(f"Missing source columns: {missing}")
    if len(source) != EXPECTED_SOURCE_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_SOURCE_ROWS} source rows, observed {len(source)}"
        )
    if source["window_id"].duplicated().any():
        raise RuntimeError("Source window_id values are not unique")
    if source["y_binary"].value_counts().to_dict() != {0: 35120, 1: 35120}:
        raise RuntimeError(
            f"Unexpected source label counts: "
            f"{source['y_binary'].value_counts().to_dict()}"
        )
    sequence_lengths = source["sequence"].astype(str).str.len()
    if not bool((sequence_lengths == SEQUENCE_LENGTH).all()):
        raise RuntimeError(
            f"Not all source sequences have length {SEQUENCE_LENGTH}"
        )
    sequence_alphabet = set("".join(source["sequence"].astype(str).tolist()))
    if not sequence_alphabet.issubset(set("ACGT")):
        raise RuntimeError(
            f"Unexpected sequence characters: {sorted(sequence_alphabet)}"
        )
    if set(source["split"].astype(str)) != {"train", "val", "test"}:
        raise RuntimeError("Unexpected split names")
    if set(source["split_seed"].astype(int)) != {SPLIT_SEED}:
        raise RuntimeError("Source split seed is not frozen at 42")
    if len(blocks) != EXPECTED_BLOCKS:
        raise RuntimeError(
            f"Expected {EXPECTED_BLOCKS} blocks, observed {len(blocks)}"
        )
    observed_block_counts = blocks["split"].value_counts().to_dict()
    if observed_block_counts != EXPECTED_BLOCK_COUNTS:
        raise RuntimeError(
            f"Unexpected block counts: {observed_block_counts}"
        )
    if source.groupby("genomic_block_id")["split"].nunique().max() != 1:
        raise RuntimeError("At least one genomic block crosses splits")

    assignment_map = blocks.set_index("genomic_block_id")["split"].to_dict()
    assigned = source["genomic_block_id"].map(assignment_map)
    if assigned.isna().any() or not bool(
        (assigned.astype(str) == source["split"].astype(str)).all()
    ):
        raise RuntimeError("Source row split disagrees with frozen block map")

    strict_keep = build_strict_keep_mask(source)
    strict_rows = source.loc[strict_keep].copy()
    strict_rows.insert(
        0,
        "original_row_index",
        np.flatnonzero(strict_keep).astype(int),
    )
    if len(strict_rows) != EXPECTED_KEPT_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_KEPT_ROWS} strict rows, "
            f"observed {len(strict_rows)}"
        )
    observed_kept_counts = strict_rows["split"].value_counts().to_dict()
    if observed_kept_counts != EXPECTED_KEPT_COUNTS:
        raise RuntimeError(
            f"Unexpected strict split counts: {observed_kept_counts}"
        )

    rf_row_indices = rf_kept["row_index"].astype(int).to_numpy()
    if not np.array_equal(
        source.iloc[rf_row_indices]["window_id"].astype(str).to_numpy(),
        rf_kept["window_id"].astype(str).to_numpy(),
    ):
        raise RuntimeError("RF row_index and source window_id are misaligned")
    strict_ids = set(strict_rows["window_id"].astype(str))
    rf_ids = set(rf_kept["window_id"].astype(str))
    if strict_ids != rf_ids:
        raise RuntimeError(
            "Recomputed strict500 IDs do not exactly match RF strict500 IDs"
        )

    min_distance, min_pair = cross_split_min_distance(strict_rows)
    if min_distance is None or min_distance <= STRICT_DISTANCE_BP:
        raise RuntimeError(
            f"Cross-split minimum distance failed: {min_distance}"
        )

    FROZEN_DIR.mkdir(parents=True, exist_ok=True)
    expected_outputs = (
        FROZEN_ROWS_TSV,
        FROZEN_IDS_TSV,
        FROZEN_BLOCK_TSV,
        FREEZE_QC_TSV,
        FREEZE_MANIFEST_JSON,
    )
    existing_outputs = [path for path in expected_outputs if path.exists()]
    if existing_outputs and len(existing_outputs) != len(expected_outputs):
        raise RuntimeError(
            "Partial frozen output exists; inspect before rerunning: "
            + ", ".join(str(path) for path in existing_outputs)
        )

    if not existing_outputs:
        atomic_write_dataframe(strict_rows, FROZEN_ROWS_TSV)
        atomic_write_dataframe(
            strict_rows[
                [
                    "original_row_index",
                    "window_id",
                    "split",
                    "y_binary",
                    "genomic_block_id",
                ]
            ],
            FROZEN_IDS_TSV,
        )
        tmp_block = FROZEN_BLOCK_TSV.with_suffix(
            FROZEN_BLOCK_TSV.suffix + ".tmp"
        )
        shutil.copyfile(SOURCE_BLOCK_TSV, tmp_block)
        os.replace(tmp_block, FROZEN_BLOCK_TSV)

        qc_rows = []
        for split_name in ("train", "val", "test"):
            subset = strict_rows[strict_rows["split"] == split_name]
            qc_rows.append(
                {
                    "split": split_name,
                    "n": len(subset),
                    "positive": int((subset["y_binary"] == 1).sum()),
                    "negative": int((subset["y_binary"] == 0).sum()),
                    "n_blocks": int(subset["genomic_block_id"].nunique()),
                }
            )
        qc_rows.append(
            {
                "split": "all",
                "n": len(strict_rows),
                "positive": int((strict_rows["y_binary"] == 1).sum()),
                "negative": int((strict_rows["y_binary"] == 0).sum()),
                "n_blocks": int(strict_rows["genomic_block_id"].nunique()),
            }
        )
        atomic_write_dataframe(pd.DataFrame(qc_rows), FREEZE_QC_TSV)

        manifest = {
            "dataset_name": "ecoli_shared_summit_posneg201_strict500_frozen",
            "sequence_length": SEQUENCE_LENGTH,
            "split_seed": SPLIT_SEED,
            "strict_distance_bp": STRICT_DISTANCE_BP,
            "source_rows": len(source),
            "strict_rows": len(strict_rows),
            "source_label_counts": {
                str(key): int(value)
                for key, value in source["y_binary"].value_counts().items()
            },
            "strict_split_counts": {
                key: int(value) for key, value in observed_kept_counts.items()
            },
            "block_counts": {
                key: int(value) for key, value in observed_block_counts.items()
            },
            "cross_split_min_center_distance_bp": int(min_distance),
            "cross_split_min_pair": min_pair,
            "strict_ids_match_rf": True,
            "source_files": {
                str(SOURCE_SPLIT_TSV): sha256_file(SOURCE_SPLIT_TSV),
                str(SOURCE_BLOCK_TSV): sha256_file(SOURCE_BLOCK_TSV),
                str(RF_STRICT_PREDICTIONS): sha256_file(
                    RF_STRICT_PREDICTIONS
                ),
            },
            "frozen_files": {
                str(FROZEN_ROWS_TSV): sha256_file(FROZEN_ROWS_TSV),
                str(FROZEN_IDS_TSV): sha256_file(FROZEN_IDS_TSV),
                str(FROZEN_BLOCK_TSV): sha256_file(FROZEN_BLOCK_TSV),
                str(FREEZE_QC_TSV): sha256_file(FREEZE_QC_TSV),
            },
        }
        atomic_write_json(manifest, FREEZE_MANIFEST_JSON)

    frozen = pd.read_csv(FROZEN_ROWS_TSV, sep="\t")
    if len(frozen) != EXPECTED_KEPT_ROWS:
        raise RuntimeError("Frozen TSV row count changed")
    if set(frozen["window_id"].astype(str)) != strict_ids:
        raise RuntimeError("Frozen TSV IDs differ from recomputed strict IDs")

    with open(FREEZE_MANIFEST_JSON) as handle:
        manifest = json.load(handle)
    if (
        manifest["frozen_files"][str(FROZEN_ROWS_TSV)]
        != sha256_file(FROZEN_ROWS_TSV)
    ):
        raise RuntimeError("Frozen TSV SHA256 no longer matches manifest")

    print("FREEZE_VALIDATED", flush=True)
    print(f"source_rows\t{len(source)}", flush=True)
    print(f"frozen_rows\t{len(frozen)}", flush=True)
    print(f"frozen_blocks\t{len(blocks)}", flush=True)
    print(f"cross_split_min_distance\t{min_distance}", flush=True)
    print(f"frozen_rows_sha256\t{sha256_file(FROZEN_ROWS_TSV)}", flush=True)
    return frozen, manifest


def encode_sequences(sequences):
    concatenated = "".join(sequences).encode("ascii")
    sequence_bytes = np.frombuffer(concatenated, dtype=np.uint8).reshape(
        len(sequences), SEQUENCE_LENGTH
    )
    lookup = np.zeros((256, 4), dtype=np.float32)
    lookup[ord("A"), 0] = 1.0
    lookup[ord("C"), 1] = 1.0
    lookup[ord("G"), 2] = 1.0
    lookup[ord("T"), 3] = 1.0
    encoded = lookup[sequence_bytes]
    return np.ascontiguousarray(encoded.transpose(0, 2, 1))


class IndexedSequenceDataset(Dataset):
    def __init__(self, x, y, indices):
        self.x = x
        self.y = y
        self.indices = torch.as_tensor(indices, dtype=torch.long)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row_index = self.indices[index]
        return self.x[row_index], self.y[row_index]


class SimpleCNN201(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(4, 128, kernel_size=8),
            nn.ReLU(),
            nn.Conv1d(128, 64, kernel_size=4),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(2),
            nn.Dropout(0.4),
        )
        convolution_length = SEQUENCE_LENGTH - 8 + 1
        convolution_length = convolution_length - 4 + 1
        pooled_length = convolution_length // 2
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * pooled_length, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def make_loader(dataset, shuffle, epoch=None):
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(MODEL_SEED + int(epoch))
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def predict(model, dataset, device, criterion=None):
    loader = make_loader(dataset, shuffle=False)
    model.eval()
    losses = []
    labels = []
    scores = []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            logits = model(x_batch)
            if criterion is not None:
                losses.append(float(criterion(logits, y_batch).item()))
            probability = torch.softmax(logits, dim=1)[:, 1]
            labels.append(y_batch.cpu().numpy())
            scores.append(probability.cpu().numpy())
    y_true = np.concatenate(labels)
    score = np.concatenate(scores)
    loss = float(np.mean(losses)) if losses else np.nan
    return y_true, score, loss


def metric_row(split_name, y_true, score):
    predicted = (score >= 0.5).astype(np.int8)
    return {
        "split": split_name,
        "n": len(y_true),
        "positive": int(np.sum(y_true == 1)),
        "negative": int(np.sum(y_true == 0)),
        "auroc": float(roc_auc_score(y_true, score)),
        "auprc": float(average_precision_score(y_true, score)),
        "accuracy_0.5": float(accuracy_score(y_true, predicted)),
        "f1_0.5": float(f1_score(y_true, predicted)),
    }


def train_cnn(frozen, freeze_manifest):
    OUTDIR.mkdir(parents=True, exist_ok=True)
    complete_flag = OUTDIR / "TRAINING_COMPLETE"
    if complete_flag.exists():
        print(f"Training already complete: {complete_flag}", flush=True)
        return

    set_seed(MODEL_SEED)
    requested_threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    torch.set_num_threads(max(1, requested_threads))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("CNN201_STRICT500_START", flush=True)
    print(f"device\t{device}", flush=True)
    print(f"rows\t{len(frozen)}", flush=True)
    print(f"sequence_length\t{SEQUENCE_LENGTH}", flush=True)
    print(f"split_seed\t{SPLIT_SEED}", flush=True)
    print(f"model_seed\t{MODEL_SEED}", flush=True)

    x_numpy = encode_sequences(frozen["sequence"].astype(str).tolist())
    x = torch.from_numpy(x_numpy)
    y = torch.as_tensor(
        frozen["y_binary"].astype(np.int64).to_numpy(),
        dtype=torch.long,
    )
    split = frozen["split"].astype(str).to_numpy()
    split_indices = {
        split_name: np.flatnonzero(split == split_name)
        for split_name in ("train", "val", "test")
    }
    datasets = {
        split_name: IndexedSequenceDataset(x, y, indices)
        for split_name, indices in split_indices.items()
    }

    train_labels = y[torch.as_tensor(split_indices["train"])].numpy()
    train_counts = np.bincount(train_labels, minlength=2)
    class_weights = train_counts.sum() / (2.0 * train_counts)
    class_weights_tensor = torch.as_tensor(
        class_weights,
        dtype=torch.float32,
        device=device,
    )

    model = SimpleCNN201().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    model_parameters = {
        "architecture": "SimpleCNN201",
        "conv1_filters": 128,
        "conv1_kernel": 8,
        "conv2_filters": 64,
        "conv2_kernel": 4,
        "batch_norm": True,
        "max_pool": 2,
        "cnn_dropout": 0.4,
        "dense_units": 32,
        "dense_dropout": 0.2,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": PATIENCE,
        "early_stopping_metric": "validation_auroc",
        "model_seed": MODEL_SEED,
        "split_seed": SPLIT_SEED,
        "class_weights": class_weights.tolist(),
        "input": "raw_201bp_strand_oriented_sequence_one_hot_ACGT",
    }

    initial_metadata = {
        "model_parameters": model_parameters,
        "frozen_dataset": str(FROZEN_ROWS_TSV),
        "frozen_dataset_sha256": sha256_file(FROZEN_ROWS_TSV),
        "freeze_manifest": str(FREEZE_MANIFEST_JSON),
        "freeze_manifest_sha256": sha256_file(FREEZE_MANIFEST_JSON),
        "strict_rows": len(frozen),
        "split_counts": {
            key: int(len(value)) for key, value in split_indices.items()
        },
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "python_platform": platform.platform(),
        "device": str(device),
        "test_used_for_training_or_early_stopping": False,
    }
    atomic_write_json(initial_metadata, OUTDIR / "run_metadata_initial.json")

    checkpoint_path = OUTDIR / "last_checkpoint.pt"
    best_model_path = OUTDIR / "best_model.pt"
    history_path = OUTDIR / "training_history.tsv"
    start_epoch = 1
    best_val_auc = -np.inf
    best_epoch = None
    patience_counter = 0
    history = []

    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val_auc = float(checkpoint["best_val_auc"])
        best_epoch = int(checkpoint["best_epoch"])
        patience_counter = int(checkpoint["patience_counter"])
        history = checkpoint["history"]
        print(f"RESUME_FROM_EPOCH\t{start_epoch}", flush=True)

    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        model.train()
        batch_losses = []
        train_loader = make_loader(
            datasets["train"],
            shuffle=True,
            epoch=epoch,
        )
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))

        val_y, val_score, val_loss = predict(
            model,
            datasets["val"],
            device,
            criterion,
        )
        val_auc = float(roc_auc_score(val_y, val_score))
        val_auprc = float(average_precision_score(val_y, val_score))
        epoch_row = {
            "epoch": epoch,
            "train_loss": float(np.mean(batch_losses)),
            "val_loss": val_loss,
            "val_auroc": val_auc,
            "val_auprc": val_auprc,
        }
        history.append(epoch_row)
        atomic_write_dataframe(pd.DataFrame(history), history_path)

        improved = val_auc > best_val_auc
        if improved:
            best_val_auc = val_auc
            best_epoch = epoch
            patience_counter = 0
            atomic_torch_save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_auroc": val_auc,
                    "val_auprc": val_auprc,
                    "model_parameters": model_parameters,
                    "frozen_dataset_sha256": sha256_file(FROZEN_ROWS_TSV),
                },
                best_model_path,
            )
        else:
            patience_counter += 1

        atomic_torch_save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "best_val_auc": best_val_auc,
                "best_epoch": best_epoch,
                "patience_counter": patience_counter,
                "history": history,
            },
            checkpoint_path,
        )
        print(
            f"EPOCH\t{epoch}\ttrain_loss={epoch_row['train_loss']:.6f}"
            f"\tval_loss={val_loss:.6f}\tval_auroc={val_auc:.6f}"
            f"\tval_auprc={val_auprc:.6f}"
            f"\tbest_epoch={best_epoch}\tpatience={patience_counter}/{PATIENCE}",
            flush=True,
        )
        if patience_counter >= PATIENCE:
            print(f"EARLY_STOP\t{epoch}", flush=True)
            break

    if not best_model_path.exists():
        raise RuntimeError("No best model checkpoint was produced")
    best_checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])

    metrics = []
    all_scores = np.full(len(frozen), np.nan, dtype=np.float64)
    for split_name in ("train", "val", "test"):
        split_y, split_score, _ = predict(
            model,
            datasets[split_name],
            device,
        )
        metrics.append(metric_row(split_name, split_y, split_score))
        all_scores[split_indices[split_name]] = split_score
    if np.isnan(all_scores).any():
        raise RuntimeError("Some frozen rows did not receive a prediction")

    atomic_write_dataframe(pd.DataFrame(metrics), OUTDIR / "metrics.tsv")
    prediction_columns = [
        "original_row_index",
        "window_id",
        "split",
        "y_binary",
        "chrom",
        "start",
        "end",
        "center_1based",
        "genomic_block_id",
    ]
    prediction_output = frozen[prediction_columns].copy()
    prediction_output["cnn_score"] = all_scores
    atomic_write_dataframe(
        prediction_output,
        OUTDIR / "predictions_all_splits.tsv",
    )

    final_metadata = dict(initial_metadata)
    final_metadata.update(
        {
            "best_epoch": int(best_checkpoint["epoch"]),
            "best_validation_auroc": float(best_checkpoint["val_auroc"]),
            "best_validation_auprc": float(best_checkpoint["val_auprc"]),
            "epochs_completed": int(history[-1]["epoch"]),
            "early_stopped": patience_counter >= PATIENCE,
            "metrics_file": str(OUTDIR / "metrics.tsv"),
            "predictions_file": str(
                OUTDIR / "predictions_all_splits.tsv"
            ),
            "freeze_cross_split_min_center_distance_bp": freeze_manifest[
                "cross_split_min_center_distance_bp"
            ],
        }
    )
    atomic_write_json(final_metadata, OUTDIR / "run_metadata.json")
    complete_flag.write_text("complete\n")

    print("CNN201_STRICT500_DONE", flush=True)
    print(f"best_epoch\t{best_checkpoint['epoch']}", flush=True)
    for row in metrics:
        print(
            f"METRIC\t{row['split']}\tn={row['n']}"
            f"\tauroc={row['auroc']:.6f}\tauprc={row['auprc']:.6f}",
            flush=True,
        )


def main():
    frozen, freeze_manifest = validate_and_freeze_dataset()
    train_cnn(frozen, freeze_manifest)


if __name__ == "__main__":
    main()
