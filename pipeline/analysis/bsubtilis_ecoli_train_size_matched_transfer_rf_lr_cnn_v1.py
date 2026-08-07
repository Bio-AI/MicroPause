#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


MODEL_SEED = 42
DOWNSAMPLE_SEEDS = (20260811, 20260812, 20260813)
TARGET_TRAIN_COUNTS = {0: 15564, 1: 15441}
SEQUENCE_LENGTH = 201
EXPECTED_FEATURES = 1827
C_VALUES = (0.001, 0.01, 0.1, 1.0, 10.0)
BATCH_SIZE = 128
LEARNING_RATE = 3e-4
MAX_EPOCHS = 50
PATIENCE = 8

ECOLI_RESULTS = Path("/data/szhao_data/03_Bacterial/results")
BSUB_RESULTS = Path("/data/szhao_data/03_Bacterial/species/bsubtilis/results")
OUTROOT = (
    BSUB_RESULTS
    / "cross_species_sample_size_control"
    / "ecoli_train_matched_to_bsub31005_rf_lr_cnn_v1"
)

ECOLI_STRICT = (
    ECOLI_RESULTS
    / "model_input/shared_summit_201bp_stratified_all_negative_v1"
    / "splits/block50kb_seed42_strict500_frozen"
    / "ecoli_posneg201.strict500_frozen.tsv"
)
BSUB_STRICT = (
    BSUB_RESULTS
    / "model_input/shared_summit_201bp_stratified_matched_negative_v1"
    / "splits/block50kb_seed42_strict500_frozen"
    / "bsubtilis_posneg201.strict500_frozen.tsv"
)
ECOLI_FEATURE_DIR = (
    ECOLI_RESULTS
    / "model_input/shared_summit_201bp_stratified_all_negative_v1"
    / "features/full_feature_rf_v2_dnashape"
)
BSUB_FEATURE_DIR = (
    BSUB_RESULTS
    / "model_input/shared_summit_201bp_stratified_matched_negative_v1"
    / "features/full_feature_rf_v2_dnashape_strict500_frozen_v1"
)
ECOLI_NPZ = "ecoli_full_feature_rf_v2_dnashape_matrix.npz"
BSUB_NPZ = "bsubtilis_full_feature_rf_v2_dnashape_strict500_frozen_matrix.npz"

EXPECTED_SPLITS = {
    "ecoli": {"train": 49065, "val": 10196, "test": 10465},
    "bsubtilis": {"train": 31005, "val": 6594, "test": 6551},
}


def atomic_tsv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    compression = "gzip" if path.suffix == ".gz" else None
    frame.to_csv(temporary, sep="\t", index=False, compression=compression)
    os.replace(temporary, path)


def atomic_json(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def atomic_torch_save(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def load_species(
    species: str,
    strict_path: Path,
    feature_dir: Path,
    npz_name: str,
) -> dict:
    required = (
        strict_path,
        feature_dir / npz_name,
        feature_dir / "row_metadata.tsv",
        feature_dir / "feature_names.tsv",
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.is_symlink():
            raise RuntimeError(f"Refusing symlink input: {path}")

    strict = pd.read_csv(strict_path, sep="\t", low_memory=False)
    metadata = pd.read_csv(feature_dir / "row_metadata.tsv", sep="\t")
    feature_table = pd.read_csv(feature_dir / "feature_names.tsv", sep="\t")
    feature_table = feature_table.sort_values("feature_index").reset_index(drop=True)
    if feature_table["feature_index"].astype(int).tolist() != list(range(EXPECTED_FEATURES)):
        raise RuntimeError(f"Unexpected feature indices for {species}")
    if metadata["row_index"].astype(int).tolist() != list(range(len(metadata))):
        raise RuntimeError(f"Unexpected metadata indices for {species}")
    if strict["window_id"].astype(str).duplicated().any():
        raise RuntimeError(f"Duplicate strict IDs for {species}")
    if metadata["window_id"].astype(str).duplicated().any():
        raise RuntimeError(f"Duplicate metadata IDs for {species}")
    observed = strict["split"].value_counts().to_dict()
    if observed != EXPECTED_SPLITS[species]:
        raise RuntimeError(f"Unexpected split counts for {species}: {observed}")
    if "sequence" not in strict or not strict["sequence"].astype(str).str.len().eq(SEQUENCE_LENGTH).all():
        raise RuntimeError(f"Invalid sequence lengths for {species}")

    lookup = pd.Series(
        metadata["row_index"].astype(int).to_numpy(),
        index=metadata["window_id"].astype(str),
    )
    strict["matrix_row_index"] = strict["window_id"].astype(str).map(lookup)
    if strict["matrix_row_index"].isna().any():
        raise RuntimeError(f"Strict IDs missing from matrix for {species}")
    strict["matrix_row_index"] = strict["matrix_row_index"].astype(int)
    mapped = metadata.iloc[strict["matrix_row_index"].to_numpy()].reset_index(drop=True)
    if not mapped["window_id"].astype(str).eq(strict["window_id"].astype(str)).all():
        raise RuntimeError(f"Matrix mapping mismatch for {species}")
    if not mapped["split"].astype(str).eq(strict["split"].astype(str)).all():
        raise RuntimeError(f"Split mapping mismatch for {species}")
    if not mapped["y_binary"].astype(int).eq(strict["y_binary"].astype(int)).all():
        raise RuntimeError(f"Label mapping mismatch for {species}")

    with np.load(feature_dir / npz_name, allow_pickle=True) as archive:
        x = archive["X"]
        names = archive["feature_names"].astype(str).tolist()
    if x.shape != (len(metadata), EXPECTED_FEATURES):
        raise RuntimeError(f"Unexpected matrix shape for {species}: {x.shape}")
    if names != feature_table["feature_name"].astype(str).tolist():
        raise RuntimeError(f"Feature name mismatch for {species}")
    if not np.isfinite(x).all():
        raise RuntimeError(f"Nonfinite features for {species}")
    return {
        "species": species,
        "strict": strict,
        "x": x,
        "feature_table": feature_table,
    }


def allocate_and_sample(ecoli: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = ecoli.loc[ecoli["split"].astype(str).eq("train")].copy()
    rng = np.random.default_rng(seed)
    selected_indices: list[int] = []
    allocation_rows: list[dict] = []
    for label in (0, 1):
        label_rows = train.loc[train["y_binary"].astype(int).eq(label)]
        target = TARGET_TRAIN_COUNTS[label]
        counts = (
            label_rows.groupby("genomic_block_id", sort=True)
            .size()
            .rename("n_available")
            .reset_index()
        )
        ideal = counts["n_available"].to_numpy(dtype=float) * target / len(label_rows)
        chosen = np.floor(ideal).astype(int)
        remaining = target - int(chosen.sum())
        remainders = ideal - chosen
        order = np.lexsort((counts["genomic_block_id"].astype(str).to_numpy(), -remainders))
        for position in order:
            if remaining == 0:
                break
            if chosen[position] < int(counts.iloc[position]["n_available"]):
                chosen[position] += 1
                remaining -= 1
        if remaining != 0 or int(chosen.sum()) != target:
            raise RuntimeError(f"Could not allocate exact target for label {label}")

        for position, record in counts.iterrows():
            block = record["genomic_block_id"]
            available_index = label_rows.index[
                label_rows["genomic_block_id"].eq(block)
            ].to_numpy()
            n_select = int(chosen[position])
            sampled = rng.choice(available_index, size=n_select, replace=False)
            selected_indices.extend(sampled.astype(int).tolist())
            allocation_rows.append(
                {
                    "y_binary": label,
                    "genomic_block_id": block,
                    "n_available": int(record["n_available"]),
                    "ideal_n_selected": float(ideal[position]),
                    "fractional_remainder": float(remainders[position]),
                    "n_selected": n_select,
                }
            )
    selected = ecoli.loc[sorted(selected_indices)].copy()
    if len(selected) != sum(TARGET_TRAIN_COUNTS.values()):
        raise RuntimeError("Downsample total is not exact")
    if selected["window_id"].astype(str).duplicated().any():
        raise RuntimeError("Duplicate downsample IDs")
    if not selected["split"].astype(str).eq("train").all():
        raise RuntimeError("Nontrain row entered downsample")
    observed = selected["y_binary"].astype(int).value_counts().to_dict()
    if observed != TARGET_TRAIN_COUNTS:
        raise RuntimeError(f"Downsample class counts differ: {observed}")
    return selected, pd.DataFrame(allocation_rows)


def feature_arrays(data: dict, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    indices = rows["matrix_row_index"].astype(int).to_numpy()
    x = np.ascontiguousarray(data["x"][indices], dtype=np.float32)
    y = rows["y_binary"].astype(np.int8).to_numpy()
    return x, y


def metric_row(model: str, role: str, species: str, split: str, y: np.ndarray, score: np.ndarray) -> dict:
    prevalence = float(np.mean(y == 1))
    auprc = float(average_precision_score(y, score))
    return {
        "model": model,
        "evaluation_role": role,
        "evaluation_species": species,
        "split": split,
        "n": int(len(y)),
        "positive": int(np.sum(y == 1)),
        "negative": int(np.sum(y == 0)),
        "prevalence": prevalence,
        "auroc": float(roc_auc_score(y, score)),
        "auprc": auprc,
        "auprc_minus_prevalence": auprc - prevalence,
    }


def fit_rf(x_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=500,
        random_state=MODEL_SEED,
        max_features="sqrt",
        bootstrap=True,
        criterion="gini",
        min_samples_leaf=1,
        class_weight=None,
        n_jobs=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))),
    )
    model.fit(x_train, y_train)
    return model


def fit_lr(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[StandardScaler, LogisticRegression, pd.DataFrame]:
    scaler = StandardScaler(copy=True)
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    records = []
    models = {}
    for c_value in C_VALUES:
        model = LogisticRegression(
            penalty="l2",
            C=c_value,
            solver="lbfgs",
            max_iter=2000,
            tol=1e-4,
            fit_intercept=True,
            class_weight=None,
            random_state=MODEL_SEED,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x_train_scaled, y_train)
        messages = [
            str(item.message)
            for item in caught
            if issubclass(item.category, ConvergenceWarning)
        ]
        score = model.predict_proba(x_val_scaled)[:, 1]
        records.append(
            {
                "C": c_value,
                "val_auroc": float(roc_auc_score(y_val, score)),
                "val_auprc": float(average_precision_score(y_val, score)),
                "n_iter": int(model.n_iter_[0]),
                "converged": len(messages) == 0,
                "convergence_warning": " | ".join(messages),
            }
        )
        models[c_value] = model
    best = max(records, key=lambda item: (item["val_auroc"], item["val_auprc"], -item["C"]))
    grid = pd.DataFrame(records)
    grid["selected"] = grid["C"].eq(best["C"])
    return scaler, models[best["C"]], grid


def encode_sequences(sequences: list[str]) -> np.ndarray:
    byte_array = np.frombuffer("".join(sequences).upper().encode("ascii"), dtype=np.uint8)
    byte_array = byte_array.reshape(len(sequences), SEQUENCE_LENGTH)
    lookup = np.zeros((256, 4), dtype=np.float32)
    for index, base in enumerate("ACGT"):
        lookup[ord(base), index] = 1.0
    return np.ascontiguousarray(lookup[byte_array].transpose(0, 2, 1))


class ArrayDataset(Dataset):
    def __init__(self, sequences: list[str], labels: np.ndarray):
        self.x = torch.from_numpy(encode_sequences(sequences))
        self.y = torch.as_tensor(labels.astype(np.int64), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        return self.x[index], self.y[index]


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
        pooled_length = ((SEQUENCE_LENGTH - 8 + 1) - 4 + 1) // 2
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * pooled_length, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def make_loader(dataset: Dataset, shuffle: bool, epoch: int = 0) -> DataLoader:
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(MODEL_SEED + epoch)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def cnn_predict(model: nn.Module, dataset: Dataset, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    labels = []
    scores = []
    model.eval()
    with torch.no_grad():
        for x_batch, y_batch in make_loader(dataset, False):
            logits = model(x_batch.to(device, non_blocking=True))
            scores.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            labels.append(y_batch.numpy())
    return np.concatenate(labels), np.concatenate(scores)


def fit_cnn(
    datasets: dict[str, Dataset],
    y_train: np.ndarray,
    task_dir: Path,
) -> tuple[SimpleCNN201, pd.DataFrame, dict]:
    set_seed(MODEL_SEED)
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    counts = np.bincount(y_train.astype(int), minlength=2)
    weights = counts.sum() / (2.0 * counts)
    criterion = nn.CrossEntropyLoss(
        weight=torch.as_tensor(weights, dtype=torch.float32, device=device)
    )
    model = SimpleCNN201().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    best_auc = -np.inf
    best_epoch = 0
    patience_counter = 0
    history = []
    best_path = task_dir / "cnn_best_model.pt"

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        losses = []
        for x_batch, y_batch in make_loader(datasets["source_train"], True, epoch):
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        val_y, val_score = cnn_predict(model, datasets["source_val"], device)
        val_auc = float(roc_auc_score(val_y, val_score))
        val_auprc = float(average_precision_score(val_y, val_score))
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "val_auroc": val_auc,
                "val_auprc": val_auprc,
            }
        )
        atomic_tsv(pd.DataFrame(history), task_dir / "cnn_training_history.tsv")
        if val_auc > best_auc:
            best_auc = val_auc
            best_epoch = epoch
            patience_counter = 0
            atomic_torch_save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_auroc": val_auc,
                    "val_auprc": val_auprc,
                    "model_seed": MODEL_SEED,
                },
                best_path,
            )
        else:
            patience_counter += 1
        print(
            f"CNN_EPOCH\t{epoch}\tval_auroc={val_auc:.6f}\t"
            f"best_epoch={best_epoch}\tpatience={patience_counter}/{PATIENCE}",
            flush=True,
        )
        if patience_counter >= PATIENCE:
            break
    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    metadata = {
        "device": str(device),
        "best_epoch": int(checkpoint["epoch"]),
        "best_validation_auroc": float(checkpoint["val_auroc"]),
        "best_validation_auprc": float(checkpoint["val_auprc"]),
        "epochs_completed": int(history[-1]["epoch"]),
        "early_stopped": patience_counter >= PATIENCE,
        "class_weights": weights.tolist(),
    }
    return model, pd.DataFrame(history), metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", required=True, type=int)
    args = parser.parse_args()
    if not 0 <= args.task_id < len(DOWNSAMPLE_SEEDS):
        raise ValueError("task-id must be 0..2")
    downsample_seed = DOWNSAMPLE_SEEDS[args.task_id]
    task_dir = OUTROOT / f"replicate_{args.task_id + 1}_downsample_seed_{downsample_seed}"
    if task_dir.exists():
        raise FileExistsError(task_dir)
    task_dir.mkdir(parents=True)
    print(f"TASK_START\t{args.task_id}\tdownsample_seed={downsample_seed}", flush=True)

    ecoli = load_species("ecoli", ECOLI_STRICT, ECOLI_FEATURE_DIR, ECOLI_NPZ)
    bsub = load_species("bsubtilis", BSUB_STRICT, BSUB_FEATURE_DIR, BSUB_NPZ)
    if not ecoli["feature_table"].equals(bsub["feature_table"]):
        raise RuntimeError("The two feature tables are not exactly identical")

    sampled_train, allocation = allocate_and_sample(ecoli["strict"], downsample_seed)
    id_columns = [
        column
        for column in (
            "window_id", "split", "y_binary", "chrom", "start", "end",
            "center_1based", "genomic_block_id", "matrix_row_index"
        )
        if column in sampled_train.columns
    ]
    atomic_tsv(sampled_train[id_columns], task_dir / "downsampled_ecoli_train_ids.tsv")
    atomic_tsv(allocation, task_dir / "allocation_qc.tsv")

    source_val = ecoli["strict"].loc[ecoli["strict"]["split"].eq("val")].copy()
    source_test = ecoli["strict"].loc[ecoli["strict"]["split"].eq("test")].copy()
    target_test = bsub["strict"].loc[bsub["strict"]["split"].eq("test")].copy()
    named_rows = {
        "source_train": sampled_train,
        "source_val": source_val,
        "source_test": source_test,
        "target_test": target_test,
    }

    x_train, y_train = feature_arrays(ecoli, sampled_train)
    x_val, y_val = feature_arrays(ecoli, source_val)
    x_source_test, y_source_test = feature_arrays(ecoli, source_test)
    x_target_test, y_target_test = feature_arrays(bsub, target_test)
    arrays = {
        "source_train": (x_train, y_train),
        "source_val": (x_val, y_val),
        "source_test": (x_source_test, y_source_test),
        "target_test": (x_target_test, y_target_test),
    }

    metric_records = []
    target_predictions = target_test[
        ["window_id", "y_binary", "genomic_block_id"]
    ].copy()
    rf = fit_rf(x_train, y_train)
    for name, (x_eval, y_eval) in arrays.items():
        score = rf.predict_proba(x_eval)[:, 1].astype(np.float64)
        role, split = name.rsplit("_", 1)
        species = "ecoli" if role == "source" else "bsubtilis"
        metric_records.append(metric_row("RF", role, species, split, y_eval, score))
        if name == "target_test":
            target_predictions["RF_score"] = score

    scaler, lr, lr_grid = fit_lr(x_train, y_train, x_val, y_val)
    atomic_tsv(lr_grid, task_dir / "lr_source_validation_grid.tsv")
    for name, (x_eval, y_eval) in arrays.items():
        score = lr.predict_proba(scaler.transform(x_eval))[:, 1].astype(np.float64)
        role, split = name.rsplit("_", 1)
        species = "ecoli" if role == "source" else "bsubtilis"
        metric_records.append(metric_row("LR", role, species, split, y_eval, score))
        if name == "target_test":
            target_predictions["LR_score"] = score

    cnn_datasets = {
        name: ArrayDataset(rows["sequence"].astype(str).tolist(), rows["y_binary"].astype(np.int8).to_numpy())
        for name, rows in named_rows.items()
    }
    cnn, _, cnn_metadata = fit_cnn(cnn_datasets, y_train, task_dir)
    device = next(cnn.parameters()).device
    for name, dataset in cnn_datasets.items():
        y_eval, score = cnn_predict(cnn, dataset, device)
        role, split = name.rsplit("_", 1)
        species = "ecoli" if role == "source" else "bsubtilis"
        metric_records.append(metric_row("CNN", role, species, split, y_eval, score))
        if name == "target_test":
            target_predictions["CNN_score"] = score

    metrics = pd.DataFrame(metric_records)
    metrics.insert(0, "task_id", args.task_id)
    metrics.insert(1, "downsample_seed", downsample_seed)
    atomic_tsv(metrics, task_dir / "metrics.tsv")
    atomic_tsv(target_predictions, task_dir / "target_bsub_test_predictions.tsv.gz")

    manifest = {
        "status": "complete",
        "analysis": "ecoli_train_size_matched_to_bsub_train_bidirectional_asymmetry_control",
        "task_id": args.task_id,
        "downsample_seed": downsample_seed,
        "model_seed": MODEL_SEED,
        "source_species": "ecoli",
        "target_species": "bsubtilis",
        "downsample_design": "label_x_genomic_block_id proportional largest-remainder allocation, random without replacement",
        "source_train_original_n": EXPECTED_SPLITS["ecoli"]["train"],
        "source_train_downsampled_n": int(len(sampled_train)),
        "source_train_downsampled_counts": {
            str(key): int(value)
            for key, value in sampled_train["y_binary"].astype(int).value_counts().sort_index().items()
        },
        "bsub_train_reference_n": EXPECTED_SPLITS["bsubtilis"]["train"],
        "source_validation_unchanged": True,
        "target_test_unchanged": True,
        "target_test_used_for_model_selection": False,
        "rf_parameters": {
            "n_estimators": 500,
            "random_state": MODEL_SEED,
            "max_features": "sqrt",
        },
        "lr_C_grid": list(C_VALUES),
        "lr_selected_C": float(lr.C),
        "cnn_parameters": {
            "architecture": "SimpleCNN201",
            "model_seed": MODEL_SEED,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            **cnn_metadata,
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "torch": torch.__version__,
        },
    }
    atomic_json(manifest, task_dir / "run_manifest.json")
    (task_dir / "TASK_COMPLETE").write_text("complete\n")
    print("TASK_COMPLETE", flush=True)
    for row in metric_records:
        if row["evaluation_role"] == "target" and row["split"] == "test":
            print(
                f"TARGET_TEST\t{row['model']}\tAUROC={row['auroc']:.6f}\t"
                f"AUPRC={row['auprc']:.6f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
