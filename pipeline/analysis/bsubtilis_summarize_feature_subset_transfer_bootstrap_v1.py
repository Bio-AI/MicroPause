#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(
    "/data/szhao_data/03_Bacterial/species/bsubtilis/results/"
    "cross_species_feature_transfer/full_shape_kmer_noshape_rf_lr_v1"
)
DIRECTIONS = ("ecoli_to_bsubtilis", "bsubtilis_to_ecoli")
VARIANTS = ("full", "shape_only", "kmer345_only", "no_shape")
MODELS = ("RF", "LR")
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 20260802


def atomic_tsv(frame: pd.DataFrame, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    compression = "gzip" if path.suffix == ".gz" else None
    frame.to_csv(temp, sep="\t", index=False, compression=compression)
    os.replace(temp, path)


def atomic_json(payload: dict, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bootstrap_indices(block_ids: np.ndarray) -> list[np.ndarray]:
    block_ids = np.asarray(block_ids).astype(str)
    blocks = np.array(sorted(np.unique(block_ids)))
    members = {block: np.flatnonzero(block_ids == block) for block in blocks}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    output = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = rng.choice(blocks, size=len(blocks), replace=True)
        output.append(np.concatenate([members[block] for block in sampled]))
    return output


def ci_table(replicates: pd.DataFrame, keys: list[str], metrics: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    for key, group in replicates.groupby(keys, sort=False):
        key_values = key if isinstance(key, tuple) else (key,)
        base = dict(zip(keys, key_values))
        for metric in metrics:
            values = group[metric].astype(float).to_numpy()
            rows.append(
                {
                    **base,
                    "metric": metric,
                    "bootstrap_replicates": int(len(values)),
                    "bootstrap_unit": "target_genomic_block50kb",
                    "ci_lower_2.5pct": float(np.quantile(values, 0.025)),
                    "ci_upper_97.5pct": float(np.quantile(values, 0.975)),
                    "bootstrap_mean": float(np.mean(values)),
                    "bootstrap_sd": float(np.std(values, ddof=1)),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--final-outdir", required=True, type=Path)
    args = parser.parse_args()
    workdir = args.workdir.resolve()
    final_outdir = args.final_outdir.resolve()
    if workdir.parent != ROOT.resolve() or final_outdir.parent != ROOT.resolve():
        raise RuntimeError("Summary output leaves approved result root")
    if final_outdir.name != "summary_block_bootstrap_v1":
        raise RuntimeError("Unexpected final directory name")
    if not workdir.name.startswith(final_outdir.name + ".work_"):
        raise RuntimeError("Unexpected work directory name")
    if workdir.exists() or final_outdir.exists():
        raise FileExistsError("Summary work/final directory already exists")
    workdir.mkdir(parents=True)

    metric_frames = []
    prediction_frames = []
    lr_rows = []
    task_manifests = []
    for direction in DIRECTIONS:
        for variant in VARIANTS:
            task_dir = ROOT / direction / variant
            required = (
                task_dir / "TASK_COMPLETE",
                task_dir / "metrics.tsv",
                task_dir / "target_predictions_val_test.tsv.gz",
                task_dir / "lr_source_validation_grid.tsv",
                task_dir / "run_manifest.json",
            )
            if not all(path.is_file() for path in required):
                raise FileNotFoundError(f"Incomplete task: {task_dir}")
            if (task_dir / "TASK_COMPLETE").read_text().strip() != "complete":
                raise RuntimeError(f"Invalid completion marker: {task_dir}")
            manifest = json.loads((task_dir / "run_manifest.json").read_text())
            if manifest["status"] != "complete":
                raise RuntimeError(f"Invalid manifest: {task_dir}")
            task_manifests.append(manifest)
            metric_frames.append(pd.read_csv(task_dir / "metrics.tsv", sep="\t"))
            prediction_frames.append(
                pd.read_csv(task_dir / "target_predictions_val_test.tsv.gz", sep="\t")
            )
            lr_rows.append(
                {
                    "direction": direction,
                    "variant": variant,
                    "selected_C": manifest["lr_selected_c"],
                    "selection_rule": manifest["lr_selection"],
                }
            )

    metrics = pd.concat(metric_frames, ignore_index=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    expected_metric_rows = len(DIRECTIONS) * len(VARIANTS) * len(MODELS) * 4
    if len(metrics) != expected_metric_rows:
        raise RuntimeError(f"Expected {expected_metric_rows} metrics, found {len(metrics)}")
    metric_key = ["direction", "variant", "model", "evaluation_role", "split"]
    if metrics.duplicated(metric_key).any():
        raise RuntimeError("Duplicate metric keys")
    if metrics[["auroc", "auprc", "auprc_minus_prevalence"]].isna().any().any():
        raise RuntimeError("Missing metric values")
    if predictions.duplicated(["direction", "variant", "model", "split", "window_id"]).any():
        raise RuntimeError("Duplicate prediction keys")

    target_test = metrics.loc[
        (metrics["evaluation_role"] == "target") & (metrics["split"] == "test")
    ].copy()
    source_test = metrics.loc[
        (metrics["evaluation_role"] == "source") & (metrics["split"] == "test")
    ].copy()
    source_keep = source_test[
        ["direction", "variant", "model", "auroc", "auprc", "prevalence"]
    ].rename(
        columns={
            "auroc": "source_test_auroc",
            "auprc": "source_test_auprc",
            "prevalence": "source_test_prevalence",
        }
    )
    transfer = target_test.merge(
        source_keep, on=["direction", "variant", "model"], validate="one_to_one"
    )
    transfer["auroc_excess_retained_fraction"] = (
        (transfer["auroc"] - 0.5) / (transfer["source_test_auroc"] - 0.5)
    )
    transfer["auprc_excess_retained_fraction"] = (
        transfer["auprc_minus_prevalence"]
        / (transfer["source_test_auprc"] - transfer["source_test_prevalence"])
    )

    boot_rows = []
    for direction in DIRECTIONS:
        subset = predictions.loc[
            (predictions["direction"] == direction) & (predictions["split"] == "test")
        ].copy()
        reference = subset.loc[
            (subset["variant"] == "full") & (subset["model"] == "RF")
        ].sort_values("window_id").reset_index(drop=True)
        indices = bootstrap_indices(reference["genomic_block_id"].astype(str).to_numpy())
        scores = {}
        for model in MODELS:
            for variant in VARIANTS:
                current = subset.loc[
                    (subset["model"] == model) & (subset["variant"] == variant)
                ].sort_values("window_id").reset_index(drop=True)
                if not current["window_id"].astype(str).equals(reference["window_id"].astype(str)):
                    raise RuntimeError(f"Prediction IDs differ: {direction} {model} {variant}")
                if not current["y_binary"].astype(int).equals(reference["y_binary"].astype(int)):
                    raise RuntimeError(f"Prediction labels differ: {direction} {model} {variant}")
                if not current["genomic_block_id"].astype(str).equals(reference["genomic_block_id"].astype(str)):
                    raise RuntimeError(f"Prediction blocks differ: {direction} {model} {variant}")
                scores[(model, variant)] = current["score"].astype(float).to_numpy()
        y_all = reference["y_binary"].astype(np.int8).to_numpy()
        for replicate, idx in enumerate(indices):
            y = y_all[idx]
            if len(np.unique(y)) < 2:
                continue
            prevalence = float(np.mean(y == 1))
            for model in MODELS:
                for variant in VARIANTS:
                    score = scores[(model, variant)][idx]
                    auprc = float(average_precision_score(y, score))
                    boot_rows.append(
                        {
                            "direction": direction,
                            "model": model,
                            "variant": variant,
                            "replicate": replicate,
                            "n": int(len(y)),
                            "prevalence": prevalence,
                            "auroc": float(roc_auc_score(y, score)),
                            "auprc": auprc,
                            "auprc_minus_prevalence": auprc - prevalence,
                        }
                    )
    boot = pd.DataFrame(boot_rows)
    expected_boot_rows = len(DIRECTIONS) * len(MODELS) * len(VARIANTS) * BOOTSTRAP_REPLICATES
    if len(boot) != expected_boot_rows:
        raise RuntimeError(f"Expected {expected_boot_rows} bootstrap rows, found {len(boot)}")
    boot_ci = ci_table(
        boot,
        ["direction", "model", "variant"],
        ("auroc", "auprc", "auprc_minus_prevalence"),
    )

    full = boot.loc[boot["variant"] == "full", ["direction", "model", "replicate", "auroc", "auprc"]].rename(
        columns={"auroc": "full_auroc", "auprc": "full_auprc"}
    )
    paired = boot.loc[boot["variant"] != "full"].merge(
        full, on=["direction", "model", "replicate"], validate="many_to_one"
    )
    paired["delta_auroc_vs_full"] = paired["auroc"] - paired["full_auroc"]
    paired["delta_auprc_vs_full"] = paired["auprc"] - paired["full_auprc"]
    paired_ci = ci_table(
        paired,
        ["direction", "model", "variant"],
        ("delta_auroc_vs_full", "delta_auprc_vs_full"),
    )

    point_full = target_test.loc[
        target_test["variant"] == "full",
        ["direction", "model", "auroc", "auprc"],
    ].rename(columns={"auroc": "full_auroc", "auprc": "full_auprc"})
    point_delta = target_test.loc[target_test["variant"] != "full"].merge(
        point_full, on=["direction", "model"], validate="many_to_one"
    )
    point_delta["delta_auroc_vs_full"] = point_delta["auroc"] - point_delta["full_auroc"]
    point_delta["delta_auprc_vs_full"] = point_delta["auprc"] - point_delta["full_auprc"]

    atomic_tsv(metrics, workdir / "metrics_all.tsv")
    atomic_tsv(target_test, workdir / "target_test_metrics.tsv")
    atomic_tsv(transfer, workdir / "source_target_test_transfer_efficiency.tsv")
    atomic_tsv(pd.DataFrame(lr_rows), workdir / "lr_selected_c.tsv")
    atomic_tsv(point_delta, workdir / "target_test_delta_vs_full.tsv")
    atomic_tsv(boot, workdir / "block_bootstrap_replicates.tsv.gz")
    atomic_tsv(boot_ci, workdir / "block_bootstrap_ci.tsv")
    atomic_tsv(paired, workdir / "paired_delta_vs_full_replicates.tsv.gz")
    atomic_tsv(paired_ci, workdir / "paired_delta_vs_full_ci.tsv")

    manifest = {
        "status": "complete",
        "analysis": "bidirectional_feature_subset_transfer_rf_lr_with_paired_block_bootstrap_v1",
        "directions": DIRECTIONS,
        "models": MODELS,
        "variants": VARIANTS,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_unit": "target_genomic_block50kb",
        "target_use": "zero_shot evaluation; no target training or hyperparameter selection",
        "lr_selection": "source validation only",
        "task_manifests": len(task_manifests),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sklearn_version": sklearn.__version__,
    }
    atomic_json(manifest, workdir / "run_manifest.json")
    files = sorted(path for path in workdir.iterdir() if path.is_file())
    output_manifest = pd.DataFrame(
        [
            {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in files
        ]
    )
    atomic_tsv(output_manifest, workdir / "output_manifest.tsv")
    (workdir / "RESULT_COMPLETE").write_text("complete\n")
    os.replace(workdir, final_outdir)
    print(target_test.sort_values(["direction", "model", "variant"]).to_string(index=False), flush=True)
    print(f"SUMMARY_DONE\t{final_outdir}", flush=True)


if __name__ == "__main__":
    main()
