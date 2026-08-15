#!/usr/bin/env python3
"""Summarize the 12-set bidirectional RF transfer analysis with block bootstrap."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 20260802
VARIANTS = ("full", "shape_only", "positional_only", "kmer3_only", "kmer4_only", "kmer5_only", "gc_composition_only", "stacking_energy_only", "rna_dna_hybrid_only", "rna_hairpin_mfe_only", "g4_only", "no_shape")
EXPECTED_FEATURE_COUNTS = {"full": 1827, "shape_only": 225, "positional_only": 160, "kmer3_only": 64, "kmer4_only": 256, "kmer5_only": 1024, "gc_composition_only": 15, "stacking_energy_only": 21, "rna_dna_hybrid_only": 24, "rna_hairpin_mfe_only": 6, "g4_only": 32, "no_shape": 1602}
FORMAL_FULL_TARGET = {"ecoli_to_bsubtilis": (0.5816272881392305, 0.5715214311878263), "bsubtilis_to_ecoli": (0.5260425353167320, 0.5160440914066022)}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_tsv(table: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    table.to_csv(temporary, sep="\t", index=False)
    temporary.replace(path)


def atomic_json(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def direction_definition(direction: str) -> tuple[str, str]:
    if direction == "ecoli_to_bsubtilis":
        return "ecoli", "bsubtilis"
    if direction == "bsubtilis_to_ecoli":
        return "bsubtilis", "ecoli"
    raise ValueError(direction)


def read_task(input_root: Path, direction: str, variant: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    task_root = input_root / direction / variant
    required = (task_root / "TASK_COMPLETE", task_root / "metrics.tsv", task_root / "test_predictions.tsv.gz", task_root / "selected_features.tsv", task_root / "run_manifest.json", task_root / "source_code.sha256")
    missing = [str(path) for path in required if not path.is_file() or path.is_symlink()]
    if missing:
        raise FileNotFoundError("Missing task output: " + "; ".join(missing))
    if (task_root / "TASK_COMPLETE").read_text(encoding="utf-8").strip() != "PASS":
        raise RuntimeError(f"Task is not marked PASS: {task_root}")
    metrics = pd.read_csv(task_root / "metrics.tsv", sep="\t")
    predictions = pd.read_csv(task_root / "test_predictions.tsv.gz", sep="\t", compression="gzip", low_memory=False)
    selected = pd.read_csv(task_root / "selected_features.tsv", sep="\t")
    manifest = json.loads((task_root / "run_manifest.json").read_text(encoding="utf-8"))
    source, target = direction_definition(direction)
    if len(selected) != EXPECTED_FEATURE_COUNTS[variant] or int(manifest["n_features"]) != len(selected):
        raise RuntimeError(f"Feature count mismatch for {direction}/{variant}")
    if set(metrics["evaluation_role"]) != {"source", "target"} or set(metrics["split"]) != {"test"}:
        raise RuntimeError(f"Unexpected metric roles or splits for {direction}/{variant}")
    if not metrics["direction"].eq(direction).all() or not metrics["source_species"].eq(source).all() or not metrics["target_species"].eq(target).all():
        raise RuntimeError(f"Metric direction metadata mismatch for {direction}/{variant}")
    if not predictions["direction"].eq(direction).all() or not predictions["variant"].eq(variant).all():
        raise RuntimeError(f"Prediction metadata mismatch for {direction}/{variant}")
    record = {"direction": direction, "variant": variant, "task_root": str(task_root), "metrics_sha256": sha256_file(task_root / "metrics.tsv"), "predictions_sha256": sha256_file(task_root / "test_predictions.tsv.gz"), "selected_features_sha256": sha256_file(task_root / "selected_features.tsv"), "source_code_sha256": sha256_file(task_root / "source_code.sha256")}
    return metrics, predictions, record


def check_full_metric(metrics: pd.DataFrame, direction: str) -> None:
    row = metrics.loc[metrics["evaluation_role"].eq("target")].iloc[0]
    expected_auroc, expected_auprc = FORMAL_FULL_TARGET[direction]
    if not np.isclose(row["auroc"], expected_auroc, atol=1e-12, rtol=0):
        raise RuntimeError(f"Full AUROC does not reproduce frozen result for {direction}")
    if not np.isclose(row["auprc"], expected_auprc, atol=1e-12, rtol=0):
        raise RuntimeError(f"Full AUPRC does not reproduce frozen result for {direction}")


def bootstrap_indices(block_ids: np.ndarray) -> list[np.ndarray]:
    labels = block_ids.astype(str)
    blocks = np.array(sorted(pd.unique(labels)))
    members = {block: np.flatnonzero(labels == block) for block in blocks}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return [np.concatenate([members[block] for block in rng.choice(blocks, size=len(blocks), replace=True)]) for _ in range(BOOTSTRAP_REPLICATES)]


def bootstrap_variant(direction: str, variant: str, frame: pd.DataFrame, resamples: list[np.ndarray]) -> pd.DataFrame:
    y_true = frame["y_true"].astype(np.int8).to_numpy()
    score = frame["score"].astype(np.float64).to_numpy()
    rows = []
    for replicate, sampled in enumerate(resamples):
        y = y_true[sampled]
        if len(np.unique(y)) != 2:
            raise RuntimeError(f"One-class bootstrap replicate for {direction}/{variant}: {replicate}")
        rows.append({"direction": direction, "variant": variant, "replicate": replicate, "auroc": float(roc_auc_score(y, score[sampled])), "auprc": float(average_precision_score(y, score[sampled]))})
    return pd.DataFrame(rows)


def ci_table(point_metrics: pd.DataFrame, bootstrap: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (direction, variant), point in point_metrics.groupby(["direction", "variant"], sort=False):
        values = bootstrap.loc[(bootstrap["direction"] == direction) & (bootstrap["variant"] == variant)]
        for metric in ("auroc", "auprc"):
            distribution = values[metric].to_numpy()
            rows.append({"direction": direction, "variant": variant, "metric": metric, "point_estimate": float(point.iloc[0][metric]), "ci_lower_2.5pct": float(np.quantile(distribution, 0.025)), "ci_upper_97.5pct": float(np.quantile(distribution, 0.975)), "bootstrap_mean": float(np.mean(distribution)), "bootstrap_sd": float(np.std(distribution, ddof=1)), "bootstrap_replicates": int(len(distribution)), "bootstrap_unit": "target_genomic_block50kb", "bootstrap_seed": BOOTSTRAP_SEED})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--work-dir", required=True)
    args = parser.parse_args()
    input_root = Path(args.input_root).resolve()
    work_dir = Path(args.work_dir).resolve()
    if input_root.name != "rf_feature_sets_target_test" or input_root.is_symlink():
        raise RuntimeError("Invalid RF feature-set input root")
    if work_dir.parent != input_root or work_dir.exists() or work_dir.is_symlink():
        raise RuntimeError("Work directory must be a new direct child of the input root")
    work_dir.mkdir()

    metrics_parts, manifests, targets = [], [], {}
    directions = ("ecoli_to_bsubtilis", "bsubtilis_to_ecoli")
    for direction in directions:
        for variant in VARIANTS:
            metrics, predictions, manifest = read_task(input_root, direction, variant)
            if variant == "full":
                check_full_metric(metrics, direction)
            metrics_parts.append(metrics)
            manifests.append(manifest)
            target = predictions.loc[predictions["evaluation_role"].eq("target")].copy().reset_index(drop=True)
            if target.empty:
                raise RuntimeError(f"No target predictions for {direction}/{variant}")
            targets[(direction, variant)] = target

    metrics = pd.concat(metrics_parts, ignore_index=True)
    source_metrics = metrics.loc[metrics["evaluation_role"].eq("source")].sort_values(["direction", "variant"]).reset_index(drop=True)
    target_metrics = metrics.loc[metrics["evaluation_role"].eq("target")].sort_values(["direction", "variant"]).reset_index(drop=True)
    bootstrap_parts = []
    required_columns = ["window_id", "genomic_block_id", "y_true"]
    for direction in directions:
        reference = targets[(direction, "full")]
        for variant in VARIANTS:
            if not targets[(direction, variant)][required_columns].equals(reference[required_columns]):
                raise RuntimeError(f"Target Test rows differ between variants for {direction}")
        resamples = bootstrap_indices(reference["genomic_block_id"].to_numpy())
        for variant in VARIANTS:
            bootstrap_parts.append(bootstrap_variant(direction, variant, targets[(direction, variant)], resamples))
    bootstrap = pd.concat(bootstrap_parts, ignore_index=True)
    intervals = ci_table(target_metrics, bootstrap)
    variant_manifest = pd.DataFrame({"variant": VARIANTS, "n_features": [EXPECTED_FEATURE_COUNTS[item] for item in VARIANTS]})
    atomic_tsv(source_metrics, work_dir / "source_test_metrics.tsv")
    atomic_tsv(target_metrics, work_dir / "target_test_metrics.tsv")
    atomic_tsv(bootstrap, work_dir / "target_test_block_bootstrap.tsv")
    atomic_tsv(intervals, work_dir / "target_test_block_bootstrap_ci.tsv")
    atomic_tsv(variant_manifest, work_dir / "variant_manifest.tsv")
    atomic_tsv(pd.DataFrame(manifests), work_dir / "input_task_manifest.tsv")
    atomic_json({"status": "complete", "analysis": "bidirectional RF transfer across 12 primary feature sets", "variants": list(VARIANTS), "excluded_from_primary_analysis": "kmer345_only; reserved for supplementary sensitivity analysis", "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED, "unit": "target_genomic_block50kb"}, "full_frozen_metric_check": FORMAL_FULL_TARGET, "n_task_outputs": len(manifests), "n_bootstrap_rows": int(len(bootstrap))}, work_dir / "output_manifest.json")
    (work_dir / "RESULT_COMPLETE").write_text("PASS\n", encoding="utf-8")
    print(target_metrics[["direction", "variant", "n_features", "auroc", "auprc"]].to_string(index=False), flush=True)
    print(f"RESULT_COMPLETE\t{work_dir}", flush=True)


if __name__ == "__main__":
    main()
