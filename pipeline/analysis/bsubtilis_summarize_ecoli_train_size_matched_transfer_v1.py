#!/usr/bin/env python3
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 20260814
MODELS = ("RF", "LR", "CNN")

BSUB_RESULTS = Path("/data/szhao_data/03_Bacterial/species/bsubtilis/results")
ROOT = (
    BSUB_RESULTS
    / "cross_species_sample_size_control"
    / "ecoli_train_matched_to_bsub31005_rf_lr_cnn_v1"
)
OUTDIR = ROOT / "summary_block_bootstrap_v1"
ORIGINAL_DIR = (
    BSUB_RESULTS
    / "cross_species_prediction/rf_lr_cnn_strict500_frozen_v1"
)
ORIGINAL_PREDICTIONS = ORIGINAL_DIR / "predictions_long.tsv.gz"
ORIGINAL_METRICS = ORIGINAL_DIR / "metrics_seed_and_mean_score.tsv"


def atomic_tsv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    compression = "gzip" if path.suffix == ".gz" else None
    frame.to_csv(temporary, sep="\t", index=False, compression=compression)
    os.replace(temporary, path)


def atomic_json(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def metrics(y: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    return float(roc_auc_score(y, score)), float(average_precision_score(y, score))


def ci_record(values: np.ndarray) -> dict:
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)),
        "ci_low": float(np.quantile(values, 0.025)),
        "ci_high": float(np.quantile(values, 0.975)),
        "fraction_le_zero": float(np.mean(values <= 0)),
        "fraction_ge_zero": float(np.mean(values >= 0)),
    }


def main() -> None:
    if OUTDIR.exists():
        raise FileExistsError(OUTDIR)
    for path in (ROOT, ORIGINAL_PREDICTIONS, ORIGINAL_METRICS):
        if not path.exists():
            raise FileNotFoundError(path)
        if path.is_symlink():
            raise RuntimeError(f"Refusing symlink input: {path}")
    replicate_dirs = sorted(ROOT.glob("replicate_*_downsample_seed_*"))
    if len(replicate_dirs) != 3:
        raise RuntimeError(f"Expected 3 replicate directories, found {len(replicate_dirs)}")
    for replicate_dir in replicate_dirs:
        if not (replicate_dir / "TASK_COMPLETE").is_file():
            raise RuntimeError(f"Incomplete replicate: {replicate_dir}")
    OUTDIR.mkdir(parents=True)

    original_long = pd.read_csv(ORIGINAL_PREDICTIONS, sep="\t")
    original_long = original_long.loc[
        original_long["direction"].astype(str).eq("ecoli_to_bsubtilis")
        & original_long["model"].astype(str).isin(MODELS)
        & original_long["seed"].astype(str).eq("42")
    ].copy()
    if len(original_long) != 6551 * len(MODELS):
        raise RuntimeError(f"Unexpected original prediction rows: {len(original_long)}")

    original_by_model = {}
    base = None
    for model in MODELS:
        part = original_long.loc[original_long["model"].eq(model)].copy()
        part = part.sort_values("window_id").reset_index(drop=True)
        if part["window_id"].duplicated().any():
            raise RuntimeError(f"Duplicate original IDs for {model}")
        if base is None:
            base = part[["window_id", "y_true", "genomic_block_id"]].copy()
        else:
            current = part[["window_id", "y_true", "genomic_block_id"]]
            if not current.equals(base):
                raise RuntimeError(f"Original model row mismatch for {model}")
        original_by_model[model] = part["score"].to_numpy(dtype=float)
    assert base is not None
    y = base["y_true"].to_numpy(dtype=np.int8)
    blocks = base["genomic_block_id"].astype(str).to_numpy()

    replicate_scores = {}
    replicate_metadata = []
    raw_metric_rows = []
    for replicate_index, replicate_dir in enumerate(replicate_dirs, start=1):
        prediction_path = replicate_dir / "target_bsub_test_predictions.tsv.gz"
        manifest_path = replicate_dir / "run_manifest.json"
        if not prediction_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(f"Missing replicate output in {replicate_dir}")
        predictions = pd.read_csv(prediction_path, sep="\t")
        predictions = predictions.sort_values("window_id").reset_index(drop=True)
        comparison = predictions[["window_id", "y_binary", "genomic_block_id"]].copy()
        comparison.columns = ["window_id", "y_true", "genomic_block_id"]
        comparison["genomic_block_id"] = comparison["genomic_block_id"].astype(str)
        base_comparison = base.copy()
        base_comparison["genomic_block_id"] = base_comparison["genomic_block_id"].astype(str)
        if not comparison.equals(base_comparison):
            raise RuntimeError(f"Target rows do not match original for {replicate_dir.name}")
        manifest = json.loads(manifest_path.read_text())
        downsample_seed = int(manifest["downsample_seed"])
        replicate_metadata.append(
            {
                "replicate": replicate_index,
                "downsample_seed": downsample_seed,
                "directory": str(replicate_dir),
            }
        )
        replicate_scores[replicate_index] = {}
        for model in MODELS:
            score = predictions[f"{model}_score"].to_numpy(dtype=float)
            if not np.isfinite(score).all():
                raise RuntimeError(f"Nonfinite {model} score in {replicate_dir.name}")
            replicate_scores[replicate_index][model] = score
            original_auc, original_pr = metrics(y, original_by_model[model])
            matched_auc, matched_pr = metrics(y, score)
            raw_metric_rows.append(
                {
                    "replicate": replicate_index,
                    "downsample_seed": downsample_seed,
                    "model": model,
                    "original_train_n": 49065,
                    "matched_train_n": 31005,
                    "original_auroc": original_auc,
                    "matched_auroc": matched_auc,
                    "delta_auroc_matched_minus_original": matched_auc - original_auc,
                    "original_auprc": original_pr,
                    "matched_auprc": matched_pr,
                    "delta_auprc_matched_minus_original": matched_pr - original_pr,
                }
            )
    raw_metrics = pd.DataFrame(raw_metric_rows)
    atomic_tsv(raw_metrics, OUTDIR / "replicate_metrics_and_deltas.tsv")

    summary_rows = []
    for model in MODELS:
        part = raw_metrics.loc[raw_metrics["model"].eq(model)]
        row = {
            "model": model,
            "n_downsample_replicates": len(part),
            "original_auroc_seed42": float(part["original_auroc"].iloc[0]),
            "matched_auroc_mean": float(part["matched_auroc"].mean()),
            "matched_auroc_sd": float(part["matched_auroc"].std(ddof=1)),
            "delta_auroc_mean": float(part["delta_auroc_matched_minus_original"].mean()),
            "delta_auroc_sd": float(part["delta_auroc_matched_minus_original"].std(ddof=1)),
            "original_auprc_seed42": float(part["original_auprc"].iloc[0]),
            "matched_auprc_mean": float(part["matched_auprc"].mean()),
            "matched_auprc_sd": float(part["matched_auprc"].std(ddof=1)),
            "delta_auprc_mean": float(part["delta_auprc_matched_minus_original"].mean()),
            "delta_auprc_sd": float(part["delta_auprc_matched_minus_original"].std(ddof=1)),
        }
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    atomic_tsv(summary, OUTDIR / "mean_sd_summary.tsv")

    unique_blocks = np.array(sorted(np.unique(blocks)), dtype=object)
    block_to_indices = {
        block: np.flatnonzero(blocks == block) for block in unique_blocks
    }
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_rows = []
    for bootstrap_index in range(N_BOOTSTRAP):
        sampled_blocks = rng.choice(unique_blocks, size=len(unique_blocks), replace=True)
        indices = np.concatenate([block_to_indices[block] for block in sampled_blocks])
        sampled_y = y[indices]
        if len(np.unique(sampled_y)) != 2:
            raise RuntimeError("Bootstrap replicate lost one class")
        for model in MODELS:
            original_auc, original_pr = metrics(sampled_y, original_by_model[model][indices])
            replicate_deltas_auc = []
            replicate_deltas_pr = []
            for replicate_index in range(1, 4):
                matched_auc, matched_pr = metrics(
                    sampled_y,
                    replicate_scores[replicate_index][model][indices],
                )
                delta_auc = matched_auc - original_auc
                delta_pr = matched_pr - original_pr
                replicate_deltas_auc.append(delta_auc)
                replicate_deltas_pr.append(delta_pr)
                bootstrap_rows.append(
                    {
                        "bootstrap": bootstrap_index,
                        "model": model,
                        "scope": "individual_replicate",
                        "replicate": replicate_index,
                        "delta_auroc_matched_minus_original": delta_auc,
                        "delta_auprc_matched_minus_original": delta_pr,
                    }
                )
            bootstrap_rows.append(
                {
                    "bootstrap": bootstrap_index,
                    "model": model,
                    "scope": "mean_across_3_downsample_replicates",
                    "replicate": 0,
                    "delta_auroc_matched_minus_original": float(np.mean(replicate_deltas_auc)),
                    "delta_auprc_matched_minus_original": float(np.mean(replicate_deltas_pr)),
                }
            )
    bootstrap = pd.DataFrame(bootstrap_rows)
    atomic_tsv(bootstrap, OUTDIR / "paired_block50kb_bootstrap_replicates.tsv.gz")

    ci_rows = []
    for (model, scope, replicate), part in bootstrap.groupby(
        ["model", "scope", "replicate"], sort=True
    ):
        for metric in ("auroc", "auprc"):
            values = part[f"delta_{metric}_matched_minus_original"].to_numpy(dtype=float)
            ci_rows.append(
                {
                    "model": model,
                    "scope": scope,
                    "replicate": int(replicate),
                    "metric": metric,
                    "n_bootstrap": len(values),
                    **ci_record(values),
                }
            )
    ci = pd.DataFrame(ci_rows)
    atomic_tsv(ci, OUTDIR / "paired_block50kb_bootstrap_ci.tsv")
    atomic_tsv(pd.DataFrame(replicate_metadata), OUTDIR / "replicate_manifest.tsv")

    original_metric_table = pd.read_csv(ORIGINAL_METRICS, sep="\t")
    ensemble = original_metric_table.loc[
        original_metric_table["direction"].astype(str).eq("ecoli_to_bsubtilis")
        & original_metric_table["model"].astype(str).eq("CNN_mean_score")
    ]
    manifest = {
        "status": "complete",
        "comparison": "E. coli full train 49065 versus label_x_block matched train 31005",
        "target": "B. subtilis unchanged strict500 test set",
        "primary_original_comparator": "same model seed 42 for RF, LR, and CNN",
        "cnn_ensemble_context_only": ensemble.to_dict(orient="records"),
        "n_downsample_replicates": 3,
        "n_target_rows": int(len(y)),
        "n_target_blocks": int(len(unique_blocks)),
        "n_bootstrap": N_BOOTSTRAP,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_unit": "B. subtilis genomic_block_id (50 kb), sampled with replacement",
        "test_used_for_training_or_model_selection": False,
    }
    atomic_json(manifest, OUTDIR / "run_manifest.json")
    (OUTDIR / "RESULT_COMPLETE").write_text("complete\n")
    print("SUMMARY_COMPLETE", flush=True)
    print(summary.to_csv(sep="\t", index=False), flush=True)
    mean_ci = ci.loc[ci["scope"].eq("mean_across_3_downsample_replicates")]
    print(mean_ci.to_csv(sep="\t", index=False), flush=True)


if __name__ == "__main__":
    main()
