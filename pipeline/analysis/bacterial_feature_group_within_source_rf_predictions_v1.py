#!/usr/bin/env python3
"""Reproduce RF source-Test predictions for 11 formal feature variants."""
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
from sklearn.metrics import roc_auc_score

import bacterial_bidirectional_feature_group_transfer_rf_lr_v3 as workflow


OUTROOT = Path(
    "/data/szhao_data/03_Bacterial/species/bsubtilis/results/"
    "cross_species_feature_transfer/within_vs_transfer_auroc_rf_v1/source_predictions"
)
OLDROOT = workflow.OUTROOT
VARIANTS = workflow.VARIANTS[:11]
TASKS = tuple(
    (source, variant)
    for source in ("ecoli", "bsubtilis")
    for variant in VARIANTS
)


def atomic_tsv(frame: pd.DataFrame, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    compression = "gzip" if path.suffix == ".gz" else None
    frame.to_csv(temp, sep="\t", index=False, compression=compression)
    os.replace(temp, path)


def atomic_json(payload: dict, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", required=True, type=int)
    args = parser.parse_args()
    if not 0 <= args.task_id < len(TASKS):
        raise ValueError(f"task-id must be 0..{len(TASKS) - 1}")

    source, variant = TASKS[args.task_id]
    target = "bsubtilis" if source == "ecoli" else "ecoli"
    direction = f"{source}_to_{target}"
    task_dir = (OUTROOT / direction / variant).resolve()
    if OUTROOT.resolve() not in task_dir.parents:
        raise RuntimeError("Output leaves approved result root")
    if task_dir.exists():
        raise FileExistsError(task_dir)
    task_dir.mkdir(parents=True)

    data = workflow.base.load_species(source)
    columns = workflow.variant_indices(data["features"], variant)
    _, x_train, y_train = workflow.base.select(data, "train", columns)
    test_rows, x_test, y_test = workflow.base.select(data, "test", columns)

    if variant == "full":
        model = joblib.load(data["cfg"]["rf"])
        model.n_jobs = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
        if int(model.n_features_in_) != len(columns):
            raise RuntimeError("Saved full RF feature count mismatch")
    else:
        model = workflow.base.fit_rf(x_train, y_train)

    score = model.predict_proba(x_test)[:, 1].astype(np.float64)
    observed = float(roc_auc_score(y_test, score))
    old_metrics = pd.read_csv(OLDROOT / direction / variant / "metrics.tsv", sep="\t")
    expected_row = old_metrics.loc[
        (old_metrics["model"] == "RF")
        & (old_metrics["evaluation_role"] == "source")
        & (old_metrics["split"] == "test")
    ]
    if len(expected_row) != 1:
        raise RuntimeError("Expected one prior source-Test RF metric")
    expected = float(expected_row.iloc[0]["auroc"])
    if not np.isclose(observed, expected, atol=1e-12, rtol=0):
        raise RuntimeError(f"RF AUROC reproduction failed: {observed} vs {expected}")

    required_columns = ["window_id", "y_binary", "genomic_block_id"]
    missing = sorted(set(required_columns) - set(test_rows.columns))
    if missing:
        raise RuntimeError(f"Missing source-Test metadata: {missing}")
    predictions = test_rows[required_columns].copy()
    predictions.insert(0, "direction", direction)
    predictions.insert(1, "source_species", source)
    predictions.insert(2, "target_species", target)
    predictions.insert(3, "variant", variant)
    predictions.insert(4, "model", "RF")
    predictions.insert(5, "evaluation_role", "source")
    predictions.insert(6, "split", "test")
    predictions["score"] = score
    atomic_tsv(predictions, task_dir / "source_test_predictions.tsv.gz")

    metric = pd.DataFrame(
        [
            {
                "direction": direction,
                "source_species": source,
                "target_species": target,
                "variant": variant,
                "model": "RF",
                "evaluation_species": source,
                "evaluation_role": "source",
                "split": "test",
                "n_features": int(len(columns)),
                "n": int(len(y_test)),
                "positive": int(np.sum(y_test == 1)),
                "negative": int(np.sum(y_test == 0)),
                "prevalence": float(np.mean(y_test == 1)),
                "auroc": observed,
                "prior_auroc": expected,
                "absolute_reproduction_error": abs(observed - expected),
            }
        ]
    )
    atomic_tsv(metric, task_dir / "source_test_metric.tsv")
    atomic_json(
        {
            "status": "complete",
            "task_id": args.task_id,
            "direction": direction,
            "source_species": source,
            "variant": variant,
            "n_features": int(len(columns)),
            "rf_seed": workflow.base.SEED,
            "rf_params": workflow.base.RF_PARAMS,
            "source_test_auroc": observed,
            "prior_source_test_auroc": expected,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "python": sys.version,
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "sklearn_version": sklearn.__version__,
        },
        task_dir / "run_manifest.json",
    )
    (task_dir / "TASK_COMPLETE").write_text("complete\n")
    print(f"TASK_COMPLETE\t{direction}\t{variant}\tAUROC={observed:.12f}", flush=True)


if __name__ == "__main__":
    main()
