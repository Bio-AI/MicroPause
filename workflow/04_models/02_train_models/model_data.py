"""Shared validation and reporting helpers for formal within-species models."""

import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score


SPECIES = {
    "ecoli": {"name": "Escherichia coli MG1655", "rows": 69726, "splits": {"train": 49065, "val": 10196, "test": 10465}},
    "bsubtilis": {"name": "Bacillus subtilis 168", "rows": 44150, "splits": {"train": 31005, "val": 6594, "test": 6551}},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict], fields: list[str]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def prepare_output(path: Path) -> Path:
    path = path.resolve()
    if path.exists():
        raise RuntimeError(f"Refusing to overwrite output: {path}")
    path.mkdir(parents=True)
    return path


def load_feature_matrix(species: str, matrix_path: Path, metadata_path: Path, qc_path: Path):
    if species not in SPECIES:
        raise ValueError(species)
    for path in (matrix_path, metadata_path, qc_path):
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"Missing or invalid input: {path}")
    qc = {row["metric"]: row["value"] for row in read_tsv(qc_path)}
    if qc.get("status") != "PASS":
        raise RuntimeError("Feature-matrix QC did not pass")
    matrix = np.load(matrix_path, allow_pickle=True)
    x = matrix["X"].astype(np.float32, copy=False)
    y = matrix["y"].astype(np.int8, copy=False)
    split = matrix["split"].astype(str)
    feature_names = matrix["feature_names"].astype(str)
    metadata = read_tsv(metadata_path)
    expected = SPECIES[species]
    if x.shape != (expected["rows"], 1827) or len(metadata) != expected["rows"]:
        raise RuntimeError("Unexpected formal feature-matrix dimensions")
    if len(feature_names) != 1827 or not np.isfinite(x).all():
        raise RuntimeError("Feature schema or numerical values are invalid")
    if dict(Counter(split.tolist())) != expected["splits"]:
        raise RuntimeError("Frozen split counts differ from the formal design")
    if len({row["window_id"] for row in metadata}) != expected["rows"]:
        raise RuntimeError("Duplicate window_id in feature metadata")
    if not np.array_equal(y, np.asarray([int(row["y_binary"]) for row in metadata], dtype=np.int8)):
        raise RuntimeError("Feature labels do not match row metadata")
    if not np.array_equal(split, np.asarray([row["split"] for row in metadata], dtype=str)):
        raise RuntimeError("Feature split labels do not match row metadata")
    indices = {name: np.flatnonzero(split == name) for name in ("train", "val", "test")}
    return x, y, split, feature_names, metadata, indices, qc


def metrics(split_name: str, y_true: np.ndarray, score: np.ndarray) -> dict:
    predicted = (score >= 0.5).astype(np.int8)
    return {
        "split": split_name,
        "n": int(len(y_true)),
        "positive": int((y_true == 1).sum()),
        "negative": int((y_true == 0).sum()),
        "auroc": float(roc_auc_score(y_true, score)),
        "auprc": float(average_precision_score(y_true, score)),
        "accuracy_0.5": float(accuracy_score(y_true, predicted)),
        "f1_0.5": float(f1_score(y_true, predicted)),
    }


def prediction_rows(metadata, indices, scores_by_split, score_name: str) -> list[dict]:
    rows = []
    for split_name in ("train", "val", "test"):
        for local_index, row_index in enumerate(indices[split_name]):
            item = dict(metadata[int(row_index)])
            item[score_name] = float(scores_by_split[split_name][local_index])
            rows.append(item)
    return rows
