#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score


SEED = 42
N_REPEATS = 10
EXPECTED_FEATURES = 1827
ECOLI_RESULTS = Path("/data/szhao_data/03_Bacterial/results")
BSUB_RESULTS = Path("/data/szhao_data/03_Bacterial/species/bsubtilis/results")
OUTROOT = (
    BSUB_RESULTS
    / "cross_species_feature_transfer/group_permutation_rf_lr_full_models_v1"
)
SUBSET_ROOT = (
    BSUB_RESULTS
    / "cross_species_feature_transfer/full_shape_kmer_noshape_rf_lr_v1"
)

GROUPS = (
    "DNA_shape_DNAshapeR",
    "positional_nucleotide",
    "stacking_energy",
    "RNA_DNA_hybrid_approx",
    "RNA_hairpin_MFE",
    "G4_features_python",
    "GC_composition",
    "kmer3",
    "kmer4",
    "kmer5",
)
EXPECTED_GROUP_COUNTS = {
    "DNA_shape_DNAshapeR": 225,
    "positional_nucleotide": 160,
    "stacking_energy": 21,
    "RNA_DNA_hybrid_approx": 24,
    "RNA_hairpin_MFE": 6,
    "G4_features_python": 32,
    "GC_composition": 15,
    "kmer3": 64,
    "kmer4": 256,
    "kmer5": 1024,
}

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
        "expected_splits": {"train": 31005, "val": 6594, "test": 6551},
    },
}

TASKS = (
    ("ecoli", "bsubtilis", "val"),
    ("ecoli", "bsubtilis", "test"),
    ("bsubtilis", "ecoli", "val"),
    ("bsubtilis", "ecoli", "test"),
)


def atomic_tsv(frame: pd.DataFrame, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, sep="\t", index=False)
    os.replace(temp, path)


def atomic_json(payload: dict, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def load_feature_table(species: str) -> pd.DataFrame:
    path = SPECIES[species]["feature_dir"] / "feature_names.tsv"
    table = pd.read_csv(path, sep="\t").sort_values("feature_index").reset_index(drop=True)
    if table["feature_index"].astype(int).tolist() != list(range(EXPECTED_FEATURES)):
        raise RuntimeError(f"Nonsequential feature indices for {species}")
    if table["feature_name"].astype(str).duplicated().any():
        raise RuntimeError(f"Duplicate feature names for {species}")
    counts = table["feature_group"].value_counts().to_dict()
    if counts != EXPECTED_GROUP_COUNTS:
        raise RuntimeError(f"Unexpected feature groups for {species}: {counts}")
    return table


def load_target(species: str, split: str) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    cfg = SPECIES[species]
    required = (
        cfg["strict"],
        cfg["feature_dir"] / cfg["npz"],
        cfg["feature_dir"] / "row_metadata.tsv",
        cfg["feature_dir"] / "feature_names.tsv",
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.is_symlink():
            raise RuntimeError(f"Refusing symlink input: {path}")
    strict = pd.read_csv(cfg["strict"], sep="\t", low_memory=False)
    observed = strict["split"].value_counts().to_dict()
    if observed != cfg["expected_splits"]:
        raise RuntimeError(f"Unexpected strict split counts for {species}: {observed}")
    metadata = pd.read_csv(cfg["feature_dir"] / "row_metadata.tsv", sep="\t")
    if metadata["row_index"].astype(int).tolist() != list(range(len(metadata))):
        raise RuntimeError(f"Nonsequential metadata rows for {species}")
    if metadata["window_id"].astype(str).duplicated().any():
        raise RuntimeError(f"Duplicate metadata IDs for {species}")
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
        raise RuntimeError(f"Window mapping mismatch for {species}")
    if not mapped["split"].astype(str).eq(strict["split"].astype(str)).all():
        raise RuntimeError(f"Split mapping mismatch for {species}")
    if not mapped["y_binary"].astype(int).eq(strict["y_binary"].astype(int)).all():
        raise RuntimeError(f"Label mapping mismatch for {species}")

    feature_table = load_feature_table(species)
    with np.load(cfg["feature_dir"] / cfg["npz"], allow_pickle=True) as archive:
        x_all = archive["X"]
        names = archive["feature_names"].astype(str).tolist()
    if x_all.shape != (len(metadata), EXPECTED_FEATURES):
        raise RuntimeError(f"Unexpected matrix shape for {species}: {x_all.shape}")
    if names != feature_table["feature_name"].astype(str).tolist():
        raise RuntimeError(f"Feature names differ for {species}")
    rows = strict.loc[strict["split"] == split].copy().reset_index(drop=True)
    indices = rows["matrix_row_index"].astype(int).to_numpy()
    x = np.ascontiguousarray(x_all[indices], dtype=np.float32)
    y = rows["y_binary"].astype(np.int8).to_numpy()
    if not np.isfinite(x).all():
        raise RuntimeError(f"Nonfinite target features for {species}/{split}")
    return rows, feature_table, x, y


def metrics(y: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    return float(roc_auc_score(y, score)), float(average_precision_score(y, score))


def summarize(repeats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, group), frame in repeats.groupby(["model", "feature_group"], sort=False):
        rows.append(
            {
                "direction": frame["direction"].iloc[0],
                "source_species": frame["source_species"].iloc[0],
                "target_species": frame["target_species"].iloc[0],
                "split": frame["split"].iloc[0],
                "model": model,
                "feature_group": group,
                "n_features": int(frame["n_features"].iloc[0]),
                "n_repeats": int(len(frame)),
                "baseline_auroc": float(frame["baseline_auroc"].iloc[0]),
                "baseline_auprc": float(frame["baseline_auprc"].iloc[0]),
                "auroc_drop_mean": float(frame["auroc_drop"].mean()),
                "auroc_drop_sd": float(frame["auroc_drop"].std(ddof=1)),
                "auroc_drop_q025": float(frame["auroc_drop"].quantile(0.025)),
                "auroc_drop_q975": float(frame["auroc_drop"].quantile(0.975)),
                "auprc_drop_mean": float(frame["auprc_drop"].mean()),
                "auprc_drop_sd": float(frame["auprc_drop"].std(ddof=1)),
                "auprc_drop_q025": float(frame["auprc_drop"].quantile(0.025)),
                "auprc_drop_q975": float(frame["auprc_drop"].quantile(0.975)),
                "positive_auroc_drop_fraction": float((frame["auroc_drop"] > 0).mean()),
                "positive_auprc_drop_fraction": float((frame["auprc_drop"] > 0).mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", required=True, type=int)
    args = parser.parse_args()
    if not 0 <= args.task_id < len(TASKS):
        raise ValueError("task-id must be 0..3")
    source, target, split = TASKS[args.task_id]
    direction = f"{source}_to_{target}"
    task_dir = (OUTROOT / direction / split).resolve()
    if OUTROOT.resolve() not in task_dir.parents:
        raise RuntimeError("Output leaves approved result root")
    if task_dir.exists():
        raise FileExistsError(task_dir)
    task_dir.mkdir(parents=True)
    print(f"TASK_START\t{args.task_id}\t{direction}\t{split}", flush=True)

    source_features = load_feature_table(source)
    rows, target_features, x, y = load_target(target, split)
    if not source_features.equals(target_features):
        raise RuntimeError("Source and target feature tables are not identical")
    group_columns = {
        group: target_features.loc[
            target_features["feature_group"] == group, "feature_index"
        ].astype(int).to_numpy()
        for group in GROUPS
    }

    cfg = SPECIES[source]
    for path in (cfg["rf"], cfg["lr"], cfg["scaler"]):
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.is_symlink():
            raise RuntimeError(f"Refusing symlink input: {path}")
    rf = joblib.load(cfg["rf"])
    lr = joblib.load(cfg["lr"])
    scaler = joblib.load(cfg["scaler"])
    if int(rf.n_features_in_) != EXPECTED_FEATURES:
        raise RuntimeError("RF feature count changed")
    if int(lr.n_features_in_) != EXPECTED_FEATURES or int(scaler.n_features_in_) != EXPECTED_FEATURES:
        raise RuntimeError("LR/scaler feature count changed")
    rf.n_jobs = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    x_scaled = np.ascontiguousarray(scaler.transform(x))
    baseline_scores = {
        "RF": rf.predict_proba(x)[:, 1].astype(np.float64),
        "LR": lr.predict_proba(x_scaled)[:, 1].astype(np.float64),
    }
    baseline_rows = []
    baseline_values = {}
    prior = pd.read_csv(SUBSET_ROOT / direction / "full" / "metrics.tsv", sep="\t")
    for model, score in baseline_scores.items():
        auroc, auprc = metrics(y, score)
        expected = prior.loc[
            (prior["model"] == model)
            & (prior["evaluation_role"] == "target")
            & (prior["split"] == split)
        ].iloc[0]
        if not np.isclose(auroc, expected["auroc"], atol=1e-12, rtol=0):
            raise RuntimeError(f"{model} baseline AUROC does not reproduce")
        if not np.isclose(auprc, expected["auprc"], atol=1e-12, rtol=0):
            raise RuntimeError(f"{model} baseline AUPRC does not reproduce")
        baseline_values[model] = (auroc, auprc)
        baseline_rows.append(
            {
                "direction": direction,
                "source_species": source,
                "target_species": target,
                "split": split,
                "model": model,
                "n": int(len(y)),
                "positive": int(np.sum(y == 1)),
                "negative": int(np.sum(y == 0)),
                "prevalence": float(np.mean(y == 1)),
                "baseline_auroc": auroc,
                "baseline_auprc": auprc,
            }
        )

    repeat_rows = []
    for group_index, group in enumerate(GROUPS):
        columns = group_columns[group]
        raw_original = x[:, columns].copy()
        scaled_original = x_scaled[:, columns].copy()
        try:
            for repeat in range(N_REPEATS):
                permutation_seed = SEED + group_index * 1000 + repeat
                rng = np.random.default_rng(permutation_seed)
                permutation = rng.permutation(len(y))
                x[:, columns] = raw_original[permutation]
                x_scaled[:, columns] = scaled_original[permutation]
                scores = {
                    "RF": rf.predict_proba(x)[:, 1].astype(np.float64),
                    "LR": lr.predict_proba(x_scaled)[:, 1].astype(np.float64),
                }
                for model, score in scores.items():
                    permuted_auroc, permuted_auprc = metrics(y, score)
                    baseline_auroc, baseline_auprc = baseline_values[model]
                    repeat_rows.append(
                        {
                            "direction": direction,
                            "source_species": source,
                            "target_species": target,
                            "split": split,
                            "model": model,
                            "feature_group": group,
                            "n_features": int(len(columns)),
                            "repeat": repeat,
                            "seed": permutation_seed,
                            "n": int(len(y)),
                            "baseline_auroc": baseline_auroc,
                            "baseline_auprc": baseline_auprc,
                            "permuted_auroc": permuted_auroc,
                            "permuted_auprc": permuted_auprc,
                            "auroc_drop": baseline_auroc - permuted_auroc,
                            "auprc_drop": baseline_auprc - permuted_auprc,
                        }
                    )
        finally:
            x[:, columns] = raw_original
            x_scaled[:, columns] = scaled_original
        print(f"GROUP_DONE\t{group}\t{len(columns)}", flush=True)

    repeats = pd.DataFrame(repeat_rows)
    expected_rows = len(GROUPS) * N_REPEATS * 2
    if len(repeats) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} repeat rows, found {len(repeats)}")
    if repeats.duplicated(["model", "feature_group", "repeat"]).any():
        raise RuntimeError("Duplicate permutation rows")
    summary = summarize(repeats)
    atomic_tsv(pd.DataFrame(baseline_rows), task_dir / "baseline_metrics.tsv")
    atomic_tsv(repeats, task_dir / "group_permutation_repeats.tsv")
    atomic_tsv(summary, task_dir / "group_permutation_summary.tsv")
    atomic_tsv(
        target_features.groupby("feature_group", sort=False).size().rename("n_features").reset_index(),
        task_dir / "feature_group_counts.tsv",
    )
    manifest = {
        "status": "complete",
        "task_id": args.task_id,
        "direction": direction,
        "source_species": source,
        "target_species": target,
        "split": split,
        "groups": GROUPS,
        "group_counts": EXPECTED_GROUP_COUNTS,
        "n_repeats": N_REPEATS,
        "seed_rule": "42 + group_index*1000 + repeat; same permutations for RF and LR",
        "permutation": "joint row permutation of all columns in one target feature group",
        "source_models": {"rf": str(cfg["rf"]), "lr": str(cfg["lr"]), "scaler": str(cfg["scaler"])},
        "target_use": "evaluation only; no target training or tuning",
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
    print(summary.sort_values(["model", "auroc_drop_mean"], ascending=[True, False]).to_string(index=False), flush=True)
    print(f"TASK_DONE\t{task_dir}", flush=True)


if __name__ == "__main__":
    main()
