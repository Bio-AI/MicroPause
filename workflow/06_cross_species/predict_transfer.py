#!/usr/bin/env python3
"""Evaluate frozen source-species models on the opposite species Test split."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from torch import nn


SEQUENCE_LENGTH = 201
SEEDS = (42, 1, 2)
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 20260802

SPECIES = {}


def build_species_config(project_root):
    frozen_root = project_root / "04_data/frozen_inputs"
    model_root = project_root / "05_results/02_models"
    return {
        "ecoli": {
            "display": "E. coli",
            "strict": frozen_root / "ecoli/splits/block50kb_seed42_strict500_frozen/ecoli_posneg201.strict500_frozen.tsv",
            "freeze_manifest": frozen_root / "ecoli/splits/block50kb_seed42_strict500_frozen/freeze_manifest.json",
            "feature_dir": model_root / "ecoli/01_features/handcrafted_1827",
            "npz": "ecoli_features_1827.npz",
            "rf": model_root / "ecoli/02_training/rf/random_forest.joblib",
            "lr": model_root / "ecoli/02_training/lr/logistic_regression.joblib",
            "scaler": model_root / "ecoli/02_training/lr/standard_scaler.joblib",
            "cnn_root": model_root / "ecoli/02_training/cnn",
        },
        "bsubtilis": {
            "display": "B. subtilis",
            "strict": frozen_root / "bsubtilis/splits/block50kb_seed42_strict500_frozen/bsubtilis_posneg201.strict500_frozen.tsv",
            "freeze_manifest": frozen_root / "bsubtilis/splits/block50kb_seed42_strict500_frozen/freeze_manifest.json",
            "feature_dir": model_root / "bsubtilis/01_features/handcrafted_1827",
            "npz": "bsubtilis_features_1827.npz",
            "rf": model_root / "bsubtilis/02_training/rf/random_forest.joblib",
            "lr": model_root / "bsubtilis/02_training/lr/logistic_regression.joblib",
            "scaler": model_root / "bsubtilis/02_training/lr/standard_scaler.joblib",
            "cnn_root": model_root / "bsubtilis/02_training/cnn",
        },
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_tsv(frame, path):
    frame.to_csv(path, sep="\t", index=False)


def write_json(obj, path):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, sort_keys=True)
        handle.write("\n")


def read_feature_table(path):
    table = pd.read_csv(path, sep="\t")
    required = {"feature_index", "feature_name", "feature_group"}
    if not required.issubset(table.columns):
        raise RuntimeError(f"Invalid feature table: {path}")
    if table["feature_index"].tolist() != list(range(len(table))):
        raise RuntimeError(f"Nonsequential feature indices: {path}")
    return table


def load_species(key):
    cfg = SPECIES[key]
    required_paths = [
        cfg["strict"],
        cfg["freeze_manifest"],
        cfg["feature_dir"] / cfg["npz"],
        cfg["feature_dir"] / "row_metadata.tsv",
        cfg["feature_dir"] / "feature_names.tsv",
        cfg["rf"],
        cfg["lr"],
        cfg["scaler"],
    ]
    for seed in SEEDS:
        required_paths.append(
            cfg["cnn_root"] / f"seed_{seed}/best_model.pt"
        )
    missing = [str(path) for path in required_paths if not path.is_file() or path.is_symlink()]
    if missing:
        raise FileNotFoundError(f"Missing required inputs for {key}: {missing}")

    with cfg["freeze_manifest"].open() as handle:
        freeze_manifest = json.load(handle)
    if sha256_file(cfg["strict"]) not in freeze_manifest.get("frozen_files", {}).values():
        raise RuntimeError(f"Frozen strict input hash is absent from its manifest for {key}")

    strict = pd.read_csv(cfg["strict"], sep="\t", low_memory=False)
    required_columns = {
        "chrom",
        "start",
        "end",
        "strand",
        "window_id",
        "sequence",
        "y_binary",
        "center_1based",
        "genomic_block_id",
        "split",
    }
    if not required_columns.issubset(strict.columns):
        raise RuntimeError(f"Missing strict dataset columns for {key}")
    if strict["window_id"].duplicated().any():
        raise RuntimeError(f"Duplicate window IDs for {key}")
    if not strict["sequence"].astype(str).str.len().eq(SEQUENCE_LENGTH).all():
        raise RuntimeError(f"Non-201-bp sequences for {key}")
    alphabet = set("".join(strict["sequence"].astype(str).tolist()))
    if not alphabet.issubset(set("ACGT")):
        raise RuntimeError(f"Unexpected sequence alphabet for {key}: {alphabet}")
    if not (strict["end"].astype(int) - strict["start"].astype(int)).eq(201).all():
        raise RuntimeError(f"Invalid genomic window length for {key}")
    if not strict["center_1based"].astype(int).eq(strict["start"].astype(int) + 101).all():
        raise RuntimeError(f"Pause center mismatch for {key}")
    if set(strict["split"]) != {"train", "val", "test"}:
        raise RuntimeError(f"Unexpected split labels for {key}")
    if set(strict["y_binary"].astype(int)) != {0, 1}:
        raise RuntimeError(f"Unexpected class labels for {key}")

    metadata = pd.read_csv(cfg["feature_dir"] / "row_metadata.tsv", sep="\t")
    if metadata["row_index"].tolist() != list(range(len(metadata))):
        raise RuntimeError(f"Feature row indices are not sequential for {key}")
    if metadata["window_id"].duplicated().any():
        raise RuntimeError(f"Duplicate feature window IDs for {key}")
    row_lookup = pd.Series(
        metadata["row_index"].astype(int).to_numpy(),
        index=metadata["window_id"].astype(str),
    )
    strict["matrix_row_index"] = strict["window_id"].map(row_lookup)
    if strict["matrix_row_index"].isna().any():
        raise RuntimeError(f"Strict rows missing from feature matrix for {key}")
    strict["matrix_row_index"] = strict["matrix_row_index"].astype(int)
    mapped = metadata.iloc[strict["matrix_row_index"].to_numpy()].reset_index(drop=True)
    if not mapped["window_id"].astype(str).eq(strict["window_id"].astype(str)).all():
        raise RuntimeError(f"Feature row mapping mismatch for {key}")
    if not mapped["split"].astype(str).eq(strict["split"].astype(str)).all():
        raise RuntimeError(f"Feature split mapping mismatch for {key}")
    if not mapped["y_binary"].astype(int).eq(strict["y_binary"].astype(int)).all():
        raise RuntimeError(f"Feature label mapping mismatch for {key}")

    feature_table = read_feature_table(cfg["feature_dir"] / "feature_names.tsv")
    archive = np.load(cfg["feature_dir"] / cfg["npz"])
    x = archive["X"]
    npz_names = archive["feature_names"].astype(str).tolist()
    if x.shape[1] != 1827:
        raise RuntimeError(f"Expected 1827 features for {key}, found {x.shape[1]}")
    if npz_names != feature_table["feature_name"].astype(str).tolist():
        raise RuntimeError(f"NPZ and TSV feature names differ for {key}")
    if x.shape[0] != len(metadata):
        raise RuntimeError(f"Feature matrix and metadata row counts differ for {key}")
    if not np.isfinite(x).all():
        raise RuntimeError(f"Nonfinite features for {key}")

    return {
        "key": key,
        "display": cfg["display"],
        "config": cfg,
        "strict": strict,
        "metadata": metadata,
        "feature_table": feature_table,
        "x": x,
    }


def select_matrix(data, split):
    rows = data["strict"].loc[data["strict"]["split"] == split].copy()
    indices = rows["matrix_row_index"].astype(int).to_numpy()
    x = np.ascontiguousarray(data["x"][indices], dtype=np.float32)
    y = rows["y_binary"].astype(np.int8).to_numpy()
    return rows.reset_index(drop=True), x, y


def encode_sequences(sequences):
    sequence_bytes = np.frombuffer(
        "".join(sequences).encode("ascii"), dtype=np.uint8
    ).reshape(len(sequences), SEQUENCE_LENGTH)
    lookup = np.zeros((256, 4), dtype=np.float32)
    lookup[ord("A"), 0] = 1.0
    lookup[ord("C"), 1] = 1.0
    lookup[ord("G"), 2] = 1.0
    lookup[ord("T"), 3] = 1.0
    encoded = lookup[sequence_bytes]
    return np.ascontiguousarray(encoded.transpose(0, 2, 1))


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


def predict_cnn(checkpoint_path, encoded, batch_size=512):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in checkpoint:
        raise RuntimeError(f"Unexpected CNN checkpoint: {checkpoint_path}")
    model = SimpleCNN201()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(encoded), batch_size):
            batch = torch.from_numpy(encoded[start : start + batch_size])
            probability = torch.softmax(model(batch), dim=1)[:, 1]
            scores.append(probability.numpy())
    return np.concatenate(scores).astype(np.float64)


def metric_record(direction, source, target, model, seed, y_true, score):
    return {
        "direction": direction,
        "source_species": source,
        "target_species": target,
        "model": model,
        "seed": seed,
        "n": int(len(y_true)),
        "positive": int(np.sum(y_true == 1)),
        "negative": int(np.sum(y_true == 0)),
        "positive_fraction": float(np.mean(y_true == 1)),
        "auroc": float(roc_auc_score(y_true, score)),
        "auprc": float(average_precision_score(y_true, score)),
    }


def curve_records(direction, source, target, model, seed, y_true, score):
    fpr, tpr, roc_thresholds = roc_curve(y_true, score)
    roc_rows = [
        {
            "direction": direction,
            "source_species": source,
            "target_species": target,
            "model": model,
            "seed": seed,
            "point_index": i,
            "fpr": float(fpr[i]),
            "tpr": float(tpr[i]),
            "threshold": float(roc_thresholds[i]),
        }
        for i in range(len(fpr))
    ]
    precision, recall, pr_thresholds = precision_recall_curve(y_true, score)
    pr_rows = []
    for i in range(len(precision)):
        pr_rows.append(
            {
                "direction": direction,
                "source_species": source,
                "target_species": target,
                "model": model,
                "seed": seed,
                "point_index": i,
                "recall": float(recall[i]),
                "precision": float(precision[i]),
                "threshold": float(pr_thresholds[i]) if i < len(pr_thresholds) else np.nan,
            }
        )
    return roc_rows, pr_rows


def bootstrap_indices(block_ids, replicates, seed):
    block_ids = np.asarray(block_ids).astype(str)
    blocks = np.array(sorted(np.unique(block_ids)))
    members = {block: np.flatnonzero(block_ids == block) for block in blocks}
    rng = np.random.default_rng(seed)
    output = []
    for _ in range(replicates):
        sampled = rng.choice(blocks, size=len(blocks), replace=True)
        output.append(np.concatenate([members[block] for block in sampled]))
    return output


def bootstrap_metrics(direction, source, target, y_true, score_map, block_ids):
    indices = bootstrap_indices(block_ids, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED)
    replicate_rows = []
    for model, score in score_map.items():
        for replicate, idx in enumerate(indices):
            y = y_true[idx]
            if len(np.unique(y)) < 2:
                continue
            replicate_rows.append(
                {
                    "direction": direction,
                    "source_species": source,
                    "target_species": target,
                    "model": model,
                    "replicate": replicate,
                    "auroc": float(roc_auc_score(y, score[idx])),
                    "auprc": float(average_precision_score(y, score[idx])),
                }
            )
    replicates = pd.DataFrame(replicate_rows)
    ci_rows = []
    for model, group in replicates.groupby("model", sort=False):
        for metric in ("auroc", "auprc"):
            values = group[metric].to_numpy()
            ci_rows.append(
                {
                    "direction": direction,
                    "source_species": source,
                    "target_species": target,
                    "model": model,
                    "metric": metric,
                    "bootstrap_replicates": int(len(values)),
                    "bootstrap_unit": "target_genomic_block50kb",
                    "ci_lower_2.5pct": float(np.quantile(values, 0.025)),
                    "ci_upper_97.5pct": float(np.quantile(values, 0.975)),
                    "bootstrap_mean": float(np.mean(values)),
                    "bootstrap_sd": float(np.std(values, ddof=1)),
                }
            )
    return replicates, pd.DataFrame(ci_rows)


def domain_shift_records(direction, source, target, source_data, target_data):
    _, source_x, _ = select_matrix(source_data, "train")
    _, target_x, _ = select_matrix(target_data, "test")
    source_mean = source_x.mean(axis=0, dtype=np.float64)
    source_std = source_x.std(axis=0, dtype=np.float64)
    source_min = source_x.min(axis=0)
    source_max = source_x.max(axis=0)
    target_mean = target_x.mean(axis=0, dtype=np.float64)
    target_std = target_x.std(axis=0, dtype=np.float64)
    nonzero = source_std > 0
    standardized_target_mean = np.full(len(source_mean), np.nan, dtype=np.float64)
    standardized_target_mean[nonzero] = (
        target_mean[nonzero] - source_mean[nonzero]
    ) / source_std[nonzero]
    outside = ((target_x < source_min) | (target_x > source_max)).mean(axis=0)
    table = source_data["feature_table"].copy()
    table.insert(0, "direction", direction)
    table.insert(1, "source_species", source)
    table.insert(2, "target_species", target)
    table["source_train_mean"] = source_mean
    table["source_train_sd"] = source_std
    table["source_train_min"] = source_min
    table["source_train_max"] = source_max
    table["target_test_mean"] = target_mean
    table["target_test_sd"] = target_std
    table["target_mean_source_z"] = standardized_target_mean
    table["target_fraction_outside_source_train_range"] = outside
    summary_rows = []
    for group_name, group in table.groupby("feature_group", sort=False):
        z = np.abs(group["target_mean_source_z"].dropna().to_numpy())
        summary_rows.append(
            {
                "direction": direction,
                "source_species": source,
                "target_species": target,
                "feature_group": group_name,
                "n_features": int(len(group)),
                "median_abs_target_mean_source_z": float(np.median(z)) if len(z) else np.nan,
                "max_abs_target_mean_source_z": float(np.max(z)) if len(z) else np.nan,
                "median_target_fraction_outside_source_train_range": float(
                    group["target_fraction_outside_source_train_range"].median()
                ),
                "max_target_fraction_outside_source_train_range": float(
                    group["target_fraction_outside_source_train_range"].max()
                ),
            }
        )
    del source_x, target_x
    return table, pd.DataFrame(summary_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--project-root", required=True)
    args = parser.parse_args()
    project_root = Path(args.project_root).resolve()
    if not project_root.is_dir() or project_root.is_symlink():
        raise RuntimeError(f"Invalid project root: {project_root}")
    work_dir = Path(args.work_dir).resolve()
    allowed_root = (project_root / "05_results/04_cross_species").resolve()
    if allowed_root not in work_dir.parents:
        raise RuntimeError(f"Work directory leaves allowed result root: {work_dir}")
    if work_dir.exists():
        raise FileExistsError(f"Work directory already exists: {work_dir}")
    work_dir.mkdir(parents=True)

    global SPECIES
    SPECIES = build_species_config(project_root)
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))))
    data = {key: load_species(key) for key in ("ecoli", "bsubtilis")}
    if not data["ecoli"]["feature_table"].equals(data["bsubtilis"]["feature_table"]):
        raise RuntimeError("The two species do not have identical feature tables")

    directions = (("ecoli", "bsubtilis"), ("bsubtilis", "ecoli"))
    metric_rows = []
    prediction_frames = []
    roc_rows = []
    pr_rows = []
    bootstrap_frames = []
    bootstrap_ci_frames = []
    domain_frames = []
    domain_summary_frames = []

    for direction_index, (source, target) in enumerate(directions):
        direction = f"{source}_to_{target}"
        source_data = data[source]
        target_data = data[target]
        target_rows, target_x, target_y = select_matrix(target_data, "test")
        target_encoded = encode_sequences(target_rows["sequence"].astype(str).tolist())
        scores = {}

        rf = joblib.load(source_data["config"]["rf"])
        if list(rf.classes_) != [0, 1] or int(rf.n_features_in_) != 1827:
            raise RuntimeError(f"Invalid source RF object for {source}")
        rf.n_jobs = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
        scores[("RF", "42")] = rf.predict_proba(target_x)[:, 1].astype(np.float64)
        del rf

        scaler = joblib.load(source_data["config"]["scaler"])
        lr = joblib.load(source_data["config"]["lr"])
        if int(scaler.n_features_in_) != 1827 or int(lr.n_features_in_) != 1827:
            raise RuntimeError(f"Invalid source LR/scaler object for {source}")
        if list(lr.classes_) != [0, 1]:
            raise RuntimeError(f"Invalid LR classes for {source}")
        target_scaled = scaler.transform(target_x)
        scores[("LR", "42")] = lr.predict_proba(target_scaled)[:, 1].astype(np.float64)
        del target_scaled, scaler, lr

        cnn_seed_scores = []
        for seed in SEEDS:
            checkpoint = (
                source_data["config"]["cnn_root"]
                / f"seed_{seed}/best_model.pt"
            )
            score = predict_cnn(checkpoint, target_encoded)
            scores[("CNN", str(seed))] = score
            cnn_seed_scores.append(score)
        cnn_mean_score = np.mean(np.vstack(cnn_seed_scores), axis=0)
        scores[("CNN_mean_score", "mean_42_1_2")] = cnn_mean_score

        base_columns = [
            "chrom",
            "start",
            "end",
            "strand",
            "window_id",
            "center_1based",
            "genomic_block_id",
            "y_binary",
        ]
        for (model, seed), score in scores.items():
            metric_rows.append(
                metric_record(direction, source, target, model, seed, target_y, score)
            )
            roc_part, pr_part = curve_records(
                direction, source, target, model, seed, target_y, score
            )
            roc_rows.extend(roc_part)
            pr_rows.extend(pr_part)
            pred = target_rows[base_columns].copy()
            pred.insert(0, "direction", direction)
            pred.insert(1, "source_species", source)
            pred.insert(2, "target_species", target)
            pred.insert(3, "model", model)
            pred.insert(4, "seed", seed)
            pred.rename(columns={"y_binary": "y_true"}, inplace=True)
            pred["score"] = score
            prediction_frames.append(pred)

        bootstrap_score_map = {
            "RF": scores[("RF", "42")],
            "LR": scores[("LR", "42")],
            "CNN_mean_score": cnn_mean_score,
        }
        boot, boot_ci = bootstrap_metrics(
            direction,
            source,
            target,
            target_y,
            bootstrap_score_map,
            target_rows["genomic_block_id"].astype(str).to_numpy(),
        )
        bootstrap_frames.append(boot)
        bootstrap_ci_frames.append(boot_ci)

        domain, domain_summary = domain_shift_records(
            direction, source, target, source_data, target_data
        )
        domain_frames.append(domain)
        domain_summary_frames.append(domain_summary)
        print(
            f"DIRECTION_COMPLETE\t{direction}\tn={len(target_y)}"
            f"\tpositive={int(target_y.sum())}",
            flush=True,
        )
        del target_x, target_encoded

    metrics = pd.DataFrame(metric_rows)
    write_tsv(metrics, work_dir / "metrics_seed_and_mean_score.tsv")
    write_tsv(pd.concat(prediction_frames, ignore_index=True), work_dir / "predictions_long.tsv.gz")
    write_tsv(pd.DataFrame(roc_rows), work_dir / "roc_curve_source_data.tsv.gz")
    write_tsv(pd.DataFrame(pr_rows), work_dir / "pr_curve_source_data.tsv.gz")
    write_tsv(pd.concat(bootstrap_frames, ignore_index=True), work_dir / "block_bootstrap_replicates.tsv.gz")
    write_tsv(pd.concat(bootstrap_ci_frames, ignore_index=True), work_dir / "block_bootstrap_ci.tsv")
    write_tsv(pd.concat(domain_frames, ignore_index=True), work_dir / "feature_domain_shift.tsv.gz")
    write_tsv(
        pd.concat(domain_summary_frames, ignore_index=True),
        work_dir / "feature_domain_shift_group_summary.tsv",
    )

    summary_rows = []
    for direction, group in metrics.groupby("direction", sort=False):
        for model in ("RF", "LR"):
            row = group[group["model"] == model].iloc[0]
            summary_rows.append(
                {
                    "direction": direction,
                    "model": model,
                    "n_seeds": 1,
                    "auroc_mean": row["auroc"],
                    "auroc_sd": 0.0,
                    "auprc_mean": row["auprc"],
                    "auprc_sd": 0.0,
                    "positive_fraction": row["positive_fraction"],
                }
            )
        cnn = group[(group["model"] == "CNN") & (group["seed"].isin([str(x) for x in SEEDS]))]
        summary_rows.append(
            {
                "direction": direction,
                "model": "CNN",
                "n_seeds": len(cnn),
                "auroc_mean": float(cnn["auroc"].mean()),
                "auroc_sd": float(cnn["auroc"].std(ddof=1)),
                "auprc_mean": float(cnn["auprc"].mean()),
                "auprc_sd": float(cnn["auprc"].std(ddof=1)),
                "positive_fraction": float(cnn["positive_fraction"].iloc[0]),
            }
        )
    write_tsv(pd.DataFrame(summary_rows), work_dir / "metrics_summary_mean_sd.tsv")

    input_files = []
    for key, cfg in SPECIES.items():
        paths = [
            cfg["strict"],
            cfg["freeze_manifest"],
            cfg["feature_dir"] / cfg["npz"],
            cfg["feature_dir"] / "row_metadata.tsv",
            cfg["feature_dir"] / "feature_names.tsv",
            cfg["rf"],
            cfg["lr"],
            cfg["scaler"],
        ] + [
            cfg["cnn_root"] / f"seed_{seed}/best_model.pt"
            for seed in SEEDS
        ]
        input_files.extend(paths)
    manifest = {
        "status": "PASS",
        "analysis": "bidirectional_cross_species_prediction_rf_lr_cnn_target_test",
        "directions": ["ecoli_to_bsubtilis", "bsubtilis_to_ecoli"],
        "models": ["RF", "LR", "CNN_seed42", "CNN_seed1", "CNN_seed2"],
        "sequence_length": SEQUENCE_LENGTH,
        "feature_count": 1827,
        "lr_scaling_rule": "source_train_fitted_scaler_only_no_target_refit",
        "target_evaluation_split": "test_only",
        "cnn_summary": "mean_and_sample_sd_across_seeds_42_1_2",
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_unit": "target_genomic_block50kb",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "input_sha256": {str(path): sha256_file(path) for path in input_files},
    }
    write_json(manifest, work_dir / "run_manifest.json")
    output_files = sorted(path for path in work_dir.iterdir() if path.is_file())
    write_tsv(
        pd.DataFrame(
            [{"file": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size} for path in output_files]
        ),
        work_dir / "output_manifest.tsv",
    )
    (work_dir / "RESULT_COMPLETE").write_text("PASS\n", encoding="utf-8")
    print("CROSS_SPECIES_PREDICTION_PASS", flush=True)
    for row in summary_rows:
        print(
            "SUMMARY\t{direction}\t{model}\tAUROC={auroc_mean:.6f}+/-{auroc_sd:.6f}"
            "\tAUPRC={auprc_mean:.6f}+/-{auprc_sd:.6f}".format(**row),
            flush=True,
        )


if __name__ == "__main__":
    main()
