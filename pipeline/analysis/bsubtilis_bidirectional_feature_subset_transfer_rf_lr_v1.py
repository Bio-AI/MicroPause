#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


SEED = 42
C_VALUES = (0.001, 0.01, 0.1, 1.0, 10.0)
SOLVER = "lbfgs"
MAX_ITER = 2000
TOL = 1e-4
EXPECTED_FEATURES = 1827

ECOLI_RESULTS = Path("/data/szhao_data/03_Bacterial/results")
BSUB_RESULTS = Path("/data/szhao_data/03_Bacterial/species/bsubtilis/results")
OUTROOT = (
    BSUB_RESULTS
    / "cross_species_feature_transfer/full_shape_kmer_noshape_rf_lr_v1"
)
PRIOR_CROSS_METRICS = (
    BSUB_RESULTS
    / "cross_species_prediction/rf_lr_cnn_strict500_frozen_v1"
    / "metrics_seed_and_mean_score.tsv"
)

SPECIES = {
    "ecoli": {
        "strict": ECOLI_RESULTS
        / "model_input/shared_summit_201bp_stratified_all_negative_v1"
        / "splits/block50kb_seed42_strict500_frozen"
        / "ecoli_posneg201.strict500_frozen.tsv",
        "feature_dir": ECOLI_RESULTS
        / "model_input/shared_summit_201bp_stratified_all_negative_v1"
        / "features/full_feature_rf_v2_dnashape",
        "npz": "ecoli_full_feature_rf_v2_dnashape_matrix.npz",
        "rf": ECOLI_RESULTS
        / "model_rf/full_feature_rf_v2_dnashape_seed42_strict500"
        / "random_forest_model.joblib",
        "lr": ECOLI_RESULTS
        / "model_lr/full_feature_l2_strict500_seed42_v1"
        / "logistic_regression_model.joblib",
        "scaler": ECOLI_RESULTS
        / "model_lr/full_feature_l2_strict500_seed42_v1"
        / "standard_scaler.joblib",
        "expected_rows": 69726,
        "expected_splits": {"train": 49065, "val": 10196, "test": 10465},
    },
    "bsubtilis": {
        "strict": BSUB_RESULTS
        / "model_input/shared_summit_201bp_stratified_matched_negative_v1"
        / "splits/block50kb_seed42_strict500_frozen"
        / "bsubtilis_posneg201.strict500_frozen.tsv",
        "feature_dir": BSUB_RESULTS
        / "model_input/shared_summit_201bp_stratified_matched_negative_v1"
        / "features/full_feature_rf_v2_dnashape_strict500_frozen_v1",
        "npz": "bsubtilis_full_feature_rf_v2_dnashape_strict500_frozen_matrix.npz",
        "rf": BSUB_RESULTS
        / "model_rf/full_feature_rf_v2_dnashape_strict500_seed42_v1"
        / "random_forest_model.joblib",
        "lr": BSUB_RESULTS
        / "model_lr/full_feature_l2_strict500_seed42_v1"
        / "logistic_regression_model.joblib",
        "scaler": BSUB_RESULTS
        / "model_lr/full_feature_l2_strict500_seed42_v1"
        / "standard_scaler.joblib",
        "expected_rows": 44150,
        "expected_splits": {"train": 31005, "val": 6594, "test": 6551},
    },
}

VARIANTS = ("full", "shape_only", "kmer345_only", "no_shape")
TASKS = tuple(
    (source, variant)
    for source in ("ecoli", "bsubtilis")
    for variant in VARIANTS
)

RF_PARAMS = {
    "n_estimators": 500,
    "random_state": SEED,
    "max_features": "sqrt",
    "bootstrap": True,
    "criterion": "gini",
    "min_samples_leaf": 1,
    "class_weight": None,
}


def atomic_tsv(frame: pd.DataFrame, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    compression = "gzip" if path.suffix == ".gz" else None
    frame.to_csv(temp, sep="\t", index=False, compression=compression)
    os.replace(temp, path)


def atomic_json(payload: dict, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def load_species(key: str) -> dict:
    cfg = SPECIES[key]
    required = (
        cfg["strict"],
        cfg["feature_dir"] / cfg["npz"],
        cfg["feature_dir"] / "row_metadata.tsv",
        cfg["feature_dir"] / "feature_names.tsv",
        cfg["rf"],
        cfg["lr"],
        cfg["scaler"],
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.is_symlink():
            raise RuntimeError(f"Refusing symlink input: {path}")

    strict = pd.read_csv(cfg["strict"], sep="\t", low_memory=False)
    metadata = pd.read_csv(cfg["feature_dir"] / "row_metadata.tsv", sep="\t")
    features = pd.read_csv(cfg["feature_dir"] / "feature_names.tsv", sep="\t")
    features = features.sort_values("feature_index").reset_index(drop=True)
    if features["feature_index"].astype(int).tolist() != list(range(EXPECTED_FEATURES)):
        raise RuntimeError(f"Nonsequential feature indices for {key}")
    if features["feature_name"].duplicated().any():
        raise RuntimeError(f"Duplicate feature names for {key}")
    if metadata["row_index"].astype(int).tolist() != list(range(len(metadata))):
        raise RuntimeError(f"Nonsequential metadata rows for {key}")
    if metadata["window_id"].astype(str).duplicated().any():
        raise RuntimeError(f"Duplicate metadata IDs for {key}")
    if strict["window_id"].astype(str).duplicated().any():
        raise RuntimeError(f"Duplicate strict IDs for {key}")

    lookup = pd.Series(
        metadata["row_index"].astype(int).to_numpy(),
        index=metadata["window_id"].astype(str),
    )
    strict["matrix_row_index"] = strict["window_id"].astype(str).map(lookup)
    if strict["matrix_row_index"].isna().any():
        raise RuntimeError(f"Strict IDs missing from feature matrix for {key}")
    strict["matrix_row_index"] = strict["matrix_row_index"].astype(int)
    mapped = metadata.iloc[strict["matrix_row_index"].to_numpy()].reset_index(drop=True)
    if not mapped["window_id"].astype(str).eq(strict["window_id"].astype(str)).all():
        raise RuntimeError(f"Window mapping mismatch for {key}")
    if not mapped["split"].astype(str).eq(strict["split"].astype(str)).all():
        raise RuntimeError(f"Split mapping mismatch for {key}")
    if not mapped["y_binary"].astype(int).eq(strict["y_binary"].astype(int)).all():
        raise RuntimeError(f"Label mapping mismatch for {key}")

    observed_splits = strict["split"].value_counts().to_dict()
    if observed_splits != cfg["expected_splits"]:
        raise RuntimeError(f"Unexpected strict split counts for {key}: {observed_splits}")
    if len(strict) != cfg["expected_rows"]:
        raise RuntimeError(f"Unexpected strict row count for {key}: {len(strict)}")

    with np.load(cfg["feature_dir"] / cfg["npz"], allow_pickle=True) as archive:
        x = archive["X"]
        npz_names = archive["feature_names"].astype(str).tolist()
    if x.shape != (len(metadata), EXPECTED_FEATURES):
        raise RuntimeError(f"Unexpected feature shape for {key}: {x.shape}")
    if npz_names != features["feature_name"].astype(str).tolist():
        raise RuntimeError(f"NPZ/TSV feature names differ for {key}")
    if not np.isfinite(x).all():
        raise RuntimeError(f"Nonfinite features for {key}")
    return {"key": key, "cfg": cfg, "strict": strict, "features": features, "x": x}


def variant_indices(features: pd.DataFrame, variant: str) -> np.ndarray:
    groups = features["feature_group"].astype(str)
    if variant == "full":
        mask = np.ones(len(features), dtype=bool)
    elif variant == "shape_only":
        mask = groups.eq("DNA_shape_DNAshapeR").to_numpy()
    elif variant == "kmer345_only":
        mask = groups.isin(("kmer3", "kmer4", "kmer5")).to_numpy()
    elif variant == "no_shape":
        mask = ~groups.eq("DNA_shape_DNAshapeR").to_numpy()
    else:
        raise ValueError(variant)
    indices = np.flatnonzero(mask)
    expected = {"full": 1827, "shape_only": 225, "kmer345_only": 1344, "no_shape": 1602}
    if len(indices) != expected[variant]:
        raise RuntimeError(f"Unexpected feature count for {variant}: {len(indices)}")
    return indices


def select(data: dict, split: str, columns: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rows = data["strict"].loc[data["strict"]["split"] == split].copy()
    indices = rows["matrix_row_index"].astype(int).to_numpy()
    x = np.ascontiguousarray(data["x"][np.ix_(indices, columns)], dtype=np.float32)
    y = rows["y_binary"].astype(np.int8).to_numpy()
    return rows.reset_index(drop=True), x, y


def metric_record(
    direction: str,
    source: str,
    target: str,
    variant: str,
    model: str,
    evaluation_species: str,
    evaluation_role: str,
    split: str,
    y: np.ndarray,
    score: np.ndarray,
    n_features: int,
) -> dict:
    prevalence = float(np.mean(y == 1))
    auprc = float(average_precision_score(y, score))
    return {
        "direction": direction,
        "source_species": source,
        "target_species": target,
        "variant": variant,
        "model": model,
        "evaluation_species": evaluation_species,
        "evaluation_role": evaluation_role,
        "split": split,
        "n_features": n_features,
        "n": int(len(y)),
        "positive": int(np.sum(y == 1)),
        "negative": int(np.sum(y == 0)),
        "prevalence": prevalence,
        "auroc": float(roc_auc_score(y, score)),
        "auprc": auprc,
        "auprc_minus_prevalence": auprc - prevalence,
    }


def fit_rf(x_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    params = dict(RF_PARAMS)
    params["n_jobs"] = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    model = RandomForestClassifier(**params)
    model.fit(x_train, y_train)
    return model


def fit_lr(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[StandardScaler, LogisticRegression, pd.DataFrame]:
    scaler = StandardScaler(copy=True)
    train_scaled = scaler.fit_transform(x_train)
    val_scaled = scaler.transform(x_val)
    rows = []
    models = {}
    for c_value in C_VALUES:
        model = LogisticRegression(
            penalty="l2",
            C=c_value,
            solver=SOLVER,
            max_iter=MAX_ITER,
            tol=TOL,
            fit_intercept=True,
            class_weight=None,
            random_state=SEED,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(train_scaled, y_train)
        messages = [
            str(item.message)
            for item in caught
            if issubclass(item.category, ConvergenceWarning)
        ]
        score = model.predict_proba(val_scaled)[:, 1]
        rows.append(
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
    grid = pd.DataFrame(rows)
    best = max(rows, key=lambda row: (row["val_auroc"], row["val_auprc"], -row["C"]))
    return scaler, models[best["C"]], grid


def predict_lr(model, scaler, x: np.ndarray) -> np.ndarray:
    return model.predict_proba(scaler.transform(x))[:, 1].astype(np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", required=True, type=int)
    args = parser.parse_args()
    if not 0 <= args.task_id < len(TASKS):
        raise ValueError("task-id must be 0..7")
    source, variant = TASKS[args.task_id]
    target = "bsubtilis" if source == "ecoli" else "ecoli"
    direction = f"{source}_to_{target}"
    task_dir = (OUTROOT / direction / variant).resolve()
    if OUTROOT.resolve() not in task_dir.parents:
        raise RuntimeError("Output leaves approved result root")
    if task_dir.exists():
        raise FileExistsError(task_dir)
    task_dir.mkdir(parents=True)

    print(f"TASK_START\t{args.task_id}\t{direction}\t{variant}", flush=True)
    data = {key: load_species(key) for key in ("ecoli", "bsubtilis")}
    if not data["ecoli"]["features"].equals(data["bsubtilis"]["features"]):
        raise RuntimeError("Feature tables are not exactly identical")
    columns = variant_indices(data[source]["features"], variant)
    selected = data[source]["features"].iloc[columns].copy()
    selected.insert(0, "variant", variant)
    atomic_tsv(selected, task_dir / "selected_features.tsv")

    matrices = {}
    labels = {}
    rows_by_key = {}
    for species, role in ((source, "source"), (target, "target")):
        for split in ("train", "val", "test") if role == "source" else ("val", "test"):
            rows, x, y = select(data[species], split, columns)
            key = (role, split)
            rows_by_key[key] = rows
            matrices[key] = x
            labels[key] = y

    metric_rows = []
    prediction_frames = []
    lr_grid = pd.DataFrame()

    if variant == "full":
        rf = joblib.load(data[source]["cfg"]["rf"])
        rf.n_jobs = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
        scaler = joblib.load(data[source]["cfg"]["scaler"])
        lr = joblib.load(data[source]["cfg"]["lr"])
        if int(rf.n_features_in_) != len(columns):
            raise RuntimeError("Saved RF feature count mismatch")
        if int(scaler.n_features_in_) != len(columns) or int(lr.n_features_in_) != len(columns):
            raise RuntimeError("Saved LR/scaler feature count mismatch")
        lr_grid = pd.DataFrame(
            [{"C": float(lr.C), "val_auroc": np.nan, "val_auprc": np.nan,
              "n_iter": int(lr.n_iter_[0]), "converged": True,
              "convergence_warning": "loaded_formal_source_model"}]
        )
    else:
        rf = fit_rf(matrices[("source", "train")], labels[("source", "train")])
        scaler, lr, lr_grid = fit_lr(
            matrices[("source", "train")],
            labels[("source", "train")],
            matrices[("source", "val")],
            labels[("source", "val")],
        )
    atomic_tsv(lr_grid, task_dir / "lr_source_validation_grid.tsv")

    models = {
        "RF": lambda x: rf.predict_proba(x)[:, 1].astype(np.float64),
        "LR": lambda x: predict_lr(lr, scaler, x),
    }
    for model_name, predictor in models.items():
        for role, species in (("source", source), ("target", target)):
            for split in ("val", "test"):
                key = (role, split)
                score = predictor(matrices[key])
                metric_rows.append(
                    metric_record(
                        direction,
                        source,
                        target,
                        variant,
                        model_name,
                        species,
                        role,
                        split,
                        labels[key],
                        score,
                        len(columns),
                    )
                )
                if role == "target":
                    frame = rows_by_key[key][
                        ["window_id", "y_binary", "genomic_block_id"]
                    ].copy()
                    frame.insert(0, "direction", direction)
                    frame.insert(1, "source_species", source)
                    frame.insert(2, "target_species", target)
                    frame.insert(3, "variant", variant)
                    frame.insert(4, "model", model_name)
                    frame.insert(5, "split", split)
                    frame["score"] = score
                    prediction_frames.append(frame)

    metrics = pd.DataFrame(metric_rows)
    if variant == "full":
        prior = pd.read_csv(PRIOR_CROSS_METRICS, sep="\t")
        for model_name in ("RF", "LR"):
            observed = metrics.loc[
                (metrics["model"] == model_name)
                & (metrics["evaluation_role"] == "target")
                & (metrics["split"] == "test")
            ].iloc[0]
            expected = prior.loc[
                (prior["direction"] == direction)
                & (prior["model"] == model_name)
            ].iloc[0]
            if not np.isclose(observed["auroc"], expected["auroc"], atol=1e-12, rtol=0):
                raise RuntimeError(f"Full {model_name} AUROC does not reproduce prior result")
            if not np.isclose(observed["auprc"], expected["auprc"], atol=1e-12, rtol=0):
                raise RuntimeError(f"Full {model_name} AUPRC does not reproduce prior result")

    atomic_tsv(metrics, task_dir / "metrics.tsv")
    predictions = pd.concat(prediction_frames, ignore_index=True)
    atomic_tsv(predictions, task_dir / "target_predictions_val_test.tsv.gz")
    manifest = {
        "status": "complete",
        "task_id": args.task_id,
        "direction": direction,
        "source_species": source,
        "target_species": target,
        "variant": variant,
        "n_features": int(len(columns)),
        "feature_groups": selected["feature_group"].value_counts().to_dict(),
        "rf_params": RF_PARAMS,
        "rf_n_jobs": max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))),
        "lr_c_values": C_VALUES,
        "lr_selection": "source_validation_auroc_then_auprc_then_smaller_C",
        "lr_selected_c": float(lr.C),
        "lr_scaler_fit": "source_train_only",
        "target_data_use": "zero_shot_evaluation_only",
        "input_paths": {
            key: {
                "strict": str(value["cfg"]["strict"]),
                "matrix": str(value["cfg"]["feature_dir"] / value["cfg"]["npz"]),
            }
            for key, value in data.items()
        },
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sklearn_version": sklearn.__version__,
    }
    atomic_json(manifest, task_dir / "run_manifest.json")
    (task_dir / "TASK_COMPLETE").write_text("complete\n")
    print(metrics.to_string(index=False), flush=True)
    print(f"TASK_DONE\t{task_dir}", flush=True)


if __name__ == "__main__":
    main()
