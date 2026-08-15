#!/usr/bin/env python3
"""Train source-species RF feature-set models and evaluate frozen Test splits.

The primary analysis contains 12 variants: Full, ten atomic feature groups,
and No DNA shape.  It intentionally excludes the derived 3--5-mer combined
control, which is retained for a later supplementary sensitivity analysis.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score


EXPECTED_ROWS = {"ecoli": 69726, "bsubtilis": 44150}
EXPECTED_SPLITS = {
    "ecoli": {"train": 49065, "val": 10196, "test": 10465},
    "bsubtilis": {"train": 31005, "val": 6594, "test": 6551},
}

# Figure order: Full, ten basic biological/sequence groups, then the no-shape control.
VARIANTS = (
    "full",
    "shape_only",
    "positional_only",
    "kmer3_only",
    "kmer4_only",
    "kmer5_only",
    "gc_composition_only",
    "stacking_energy_only",
    "rna_dna_hybrid_only",
    "rna_hairpin_mfe_only",
    "g4_only",
    "no_shape",
)
VARIANT_GROUPS = {
    "shape_only": ("DNA_shape_DNAshapeR",),
    "positional_only": ("positional_nucleotide",),
    "kmer3_only": ("kmer3",),
    "kmer4_only": ("kmer4",),
    "kmer5_only": ("kmer5",),
    "gc_composition_only": ("GC_composition",),
    "stacking_energy_only": ("stacking_energy",),
    "rna_dna_hybrid_only": ("RNA_DNA_hybrid_approx",),
    "rna_hairpin_mfe_only": ("RNA_hairpin_MFE",),
    "g4_only": ("G4_features_python",),
}
EXPECTED_FEATURE_COUNTS = {
    "full": 1827,
    "shape_only": 225,
    "positional_only": 160,
    "kmer3_only": 64,
    "kmer4_only": 256,
    "kmer5_only": 1024,
    "gc_composition_only": 15,
    "stacking_energy_only": 21,
    "rna_dna_hybrid_only": 24,
    "rna_hairpin_mfe_only": 6,
    "g4_only": 32,
    "no_shape": 1602,
}
RF_PARAMETERS = {
    "n_estimators": 500,
    "random_state": 42,
    "max_features": "sqrt",
    "bootstrap": True,
    "criterion": "gini",
    "min_samples_leaf": 1,
    "class_weight": None,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_tsv(table: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    table.to_csv(temporary, sep="\t", index=False, compression="gzip" if path.suffix == ".gz" else None)
    temporary.replace(path)


def atomic_json(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def species_config(project_root: Path) -> dict:
    frozen_root = project_root / "04_data/frozen_inputs"
    model_root = project_root / "05_results/02_models"
    return {
        "ecoli": {
            "strict": frozen_root / "ecoli/splits/block50kb_seed42_strict500_frozen/ecoli_posneg201.strict500_frozen.tsv",
            "features": model_root / "ecoli/01_features/handcrafted_1827",
            "matrix": "ecoli_features_1827.npz",
            "full_model": model_root / "ecoli/02_training/rf/random_forest.joblib",
        },
        "bsubtilis": {
            "strict": frozen_root / "bsubtilis/splits/block50kb_seed42_strict500_frozen/bsubtilis_posneg201.strict500_frozen.tsv",
            "features": model_root / "bsubtilis/01_features/handcrafted_1827",
            "matrix": "bsubtilis_features_1827.npz",
            "full_model": model_root / "bsubtilis/02_training/rf/random_forest.joblib",
        },
    }


def load_species(key: str, config: dict) -> dict:
    required = (config["strict"], config["features"] / config["matrix"], config["features"] / "row_metadata.tsv", config["features"] / "feature_names.tsv", config["full_model"])
    for path in required:
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(f"Required non-symlink input missing: {path}")

    strict = pd.read_csv(config["strict"], sep="\t", low_memory=False)
    metadata = pd.read_csv(config["features"] / "row_metadata.tsv", sep="\t", low_memory=False)
    feature_table = pd.read_csv(config["features"] / "feature_names.tsv", sep="\t", low_memory=False)
    feature_table = feature_table.sort_values("feature_index").reset_index(drop=True)

    if len(strict) != EXPECTED_ROWS[key] or strict["split"].value_counts().to_dict() != EXPECTED_SPLITS[key]:
        raise RuntimeError(f"Unexpected frozen split counts for {key}")
    if strict["window_id"].astype(str).duplicated().any() or metadata["window_id"].astype(str).duplicated().any():
        raise RuntimeError(f"Duplicate window identifier for {key}")
    if feature_table["feature_index"].astype(int).tolist() != list(range(1827)):
        raise RuntimeError(f"Feature index is not 0..1826 for {key}")
    if metadata["row_index"].astype(int).tolist() != list(range(len(metadata))):
        raise RuntimeError(f"Feature row index is not sequential for {key}")

    lookup = pd.Series(metadata["row_index"].astype(int).to_numpy(), index=metadata["window_id"].astype(str))
    strict["matrix_row_index"] = strict["window_id"].astype(str).map(lookup)
    if strict["matrix_row_index"].isna().any():
        raise RuntimeError(f"Frozen rows cannot be mapped to matrix rows for {key}")
    strict["matrix_row_index"] = strict["matrix_row_index"].astype(int)
    mapped = metadata.iloc[strict["matrix_row_index"].to_numpy()].reset_index(drop=True)
    for column in ("window_id", "split", "y_binary"):
        if not mapped[column].astype(str).eq(strict[column].astype(str)).all():
            raise RuntimeError(f"Metadata disagrees with frozen table for {key}: {column}")

    with np.load(config["features"] / config["matrix"], allow_pickle=False) as archive:
        matrix = archive["X"]
        names = archive["feature_names"].astype(str).tolist()
    if matrix.shape != (len(metadata), 1827) or not np.isfinite(matrix).all():
        raise RuntimeError(f"Invalid feature matrix for {key}: {matrix.shape}")
    if names != feature_table["feature_name"].astype(str).tolist():
        raise RuntimeError(f"Feature names disagree between NPZ and TSV for {key}")
    return {"strict": strict, "feature_table": feature_table, "matrix": matrix, "config": config}


def selected_indices(feature_table: pd.DataFrame, variant: str) -> np.ndarray:
    groups = feature_table["feature_group"].astype(str).to_numpy()
    if variant == "full":
        indices = np.arange(len(feature_table), dtype=int)
    elif variant == "no_shape":
        indices = np.flatnonzero(groups != "DNA_shape_DNAshapeR")
    else:
        indices = np.flatnonzero(np.isin(groups, VARIANT_GROUPS[variant]))
    if len(indices) != EXPECTED_FEATURE_COUNTS[variant]:
        raise RuntimeError(f"{variant}: expected {EXPECTED_FEATURE_COUNTS[variant]} features, found {len(indices)}")
    return indices


def split_data(data: dict, split: str, columns: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rows = data["strict"].loc[data["strict"]["split"].eq(split)].copy().reset_index(drop=True)
    indices = rows["matrix_row_index"].astype(int).to_numpy()
    matrix = np.ascontiguousarray(data["matrix"][np.ix_(indices, columns)], dtype=np.float32)
    labels = rows["y_binary"].astype(np.int8).to_numpy()
    return rows, matrix, labels


def metric_row(direction: str, source: str, target: str, variant: str, role: str, y_true: np.ndarray, score: np.ndarray, n_features: int) -> dict:
    return {
        "direction": direction,
        "source_species": source,
        "target_species": target,
        "variant": variant,
        "model": "RF",
        "evaluation_role": role,
        "split": "test",
        "n_features": int(n_features),
        "n": int(len(y_true)),
        "positive": int(np.sum(y_true == 1)),
        "negative": int(np.sum(y_true == 0)),
        "prevalence": float(np.mean(y_true == 1)),
        "auroc": float(roc_auc_score(y_true, score)),
        "auprc": float(average_precision_score(y_true, score)),
    }


def task_definition(task_index: int) -> tuple[str, str, str]:
    if not 0 <= task_index < 2 * len(VARIANTS):
        raise ValueError(f"task-index must be 0..{2 * len(VARIANTS) - 1}")
    source = ("ecoli", "bsubtilis")[task_index // len(VARIANTS)]
    variant = VARIANTS[task_index % len(VARIANTS)]
    target = "bsubtilis" if source == "ecoli" else "ecoli"
    return source, target, variant


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--result-root", required=True)
    parser.add_argument("--task-index", required=True, type=int)
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    result_root = Path(args.result_root).resolve()
    approved_root = (project_root / "05_results/04_cross_species").resolve()
    if approved_root != result_root.parent or project_root.is_symlink():
        raise RuntimeError("Result root must be a direct child of 05_results/04_cross_species")
    source, target, variant = task_definition(args.task_index)
    direction = f"{source}_to_{target}"
    final_dir = result_root / direction / variant
    work_dir = final_dir.parent / f".{variant}.work_{os.environ.get('SLURM_JOB_ID', 'manual')}_{args.task_index}"
    if final_dir.exists() or work_dir.exists() or final_dir.is_symlink() or work_dir.is_symlink():
        raise FileExistsError(f"Refusing to overwrite task output: {final_dir}")
    work_dir.mkdir(parents=True)

    configs = species_config(project_root)
    data = {key: load_species(key, configs[key]) for key in ("ecoli", "bsubtilis")}
    if not data["ecoli"]["feature_table"].equals(data["bsubtilis"]["feature_table"]):
        raise RuntimeError("The two species feature tables are not identical")
    columns = selected_indices(data[source]["feature_table"], variant)
    selected = data[source]["feature_table"].iloc[columns].copy()
    selected.insert(0, "variant", variant)

    source_train_rows, source_train_x, source_train_y = split_data(data[source], "train", columns)
    source_test_rows, source_test_x, source_test_y = split_data(data[source], "test", columns)
    target_test_rows, target_test_x, target_test_y = split_data(data[target], "test", columns)
    del source_train_rows

    if variant == "full":
        model = joblib.load(data[source]["config"]["full_model"])
        if int(model.n_features_in_) != 1827 or list(model.classes_) != [0, 1]:
            raise RuntimeError(f"Invalid frozen full RF model for {source}")
        model_origin = "frozen_source_species_full_model"
    else:
        model = RandomForestClassifier(
            **RF_PARAMETERS,
            n_jobs=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))),
        )
        model.fit(source_train_x, source_train_y)
        model_origin = "retrained_on_source_train_only"
    model.n_jobs = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))

    source_score = model.predict_proba(source_test_x)[:, 1].astype(np.float64)
    target_score = model.predict_proba(target_test_x)[:, 1].astype(np.float64)
    metrics = pd.DataFrame((
        metric_row(direction, source, target, variant, "source", source_test_y, source_score, len(columns)),
        metric_row(direction, source, target, variant, "target", target_test_y, target_score, len(columns)),
    ))
    prediction_frames = []
    for role, rows, score in (("source", source_test_rows, source_score), ("target", target_test_rows, target_score)):
        frame = rows[["window_id", "chrom", "start", "end", "strand", "center_1based", "genomic_block_id", "y_binary"]].copy()
        frame.insert(0, "direction", direction)
        frame.insert(1, "source_species", source)
        frame.insert(2, "target_species", target)
        frame.insert(3, "variant", variant)
        frame.insert(4, "model", "RF")
        frame.insert(5, "evaluation_role", role)
        frame.rename(columns={"y_binary": "y_true"}, inplace=True)
        frame["score"] = score
        prediction_frames.append(frame)

    atomic_tsv(selected, work_dir / "selected_features.tsv")
    atomic_tsv(metrics, work_dir / "metrics.tsv")
    atomic_tsv(pd.concat(prediction_frames, ignore_index=True), work_dir / "test_predictions.tsv.gz")
    manifest = {
        "status": "complete",
        "task_index": args.task_index,
        "direction": direction,
        "source_species": source,
        "target_species": target,
        "variant": variant,
        "n_features": int(len(columns)),
        "feature_groups": selected["feature_group"].value_counts().to_dict(),
        "model": "RandomForestClassifier",
        "model_origin": model_origin,
        "rf_parameters": RF_PARAMETERS,
        "training_data": "source species Train split only" if variant != "full" else "existing frozen source-species formal full model",
        "target_data_use": "zero-shot target Test evaluation only",
        "input_sha256": {
            key: {
                "strict": sha256_file(value["config"]["strict"]),
                "feature_matrix": sha256_file(value["config"]["features"] / value["config"]["matrix"]),
            }
            for key, value in data.items()
        },
        "python": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sklearn_version": sklearn.__version__,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }
    atomic_json(manifest, work_dir / "run_manifest.json")
    (work_dir / "TASK_COMPLETE").write_text("PASS\n", encoding="utf-8")
    work_dir.replace(final_dir)
    print(metrics.to_string(index=False), flush=True)
    print(f"TASK_COMPLETE\t{final_dir}", flush=True)


if __name__ == "__main__":
    main()
