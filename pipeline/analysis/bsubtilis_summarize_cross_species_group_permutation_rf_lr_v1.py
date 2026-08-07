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


ROOT = Path(
    "/data/szhao_data/03_Bacterial/species/bsubtilis/results/"
    "cross_species_feature_transfer/group_permutation_rf_lr_full_models_v1"
)
DIRECTIONS = ("ecoli_to_bsubtilis", "bsubtilis_to_ecoli")
SPLITS = ("val", "test")
MODELS = ("RF", "LR")
EXPECTED_GROUPS = 10
EXPECTED_REPEATS = 10


def atomic_tsv(frame: pd.DataFrame, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, sep="\t", index=False)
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


def classify(row: pd.Series) -> str:
    if row["auroc_drop_q025"] > 0 and row["auprc_drop_q025"] > 0:
        return "consistent_beneficial"
    if row["auroc_drop_q975"] < 0 and row["auprc_drop_q975"] < 0:
        return "consistent_harmful"
    return "mixed_or_weak"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--final-outdir", required=True, type=Path)
    args = parser.parse_args()
    workdir = args.workdir.resolve()
    final_outdir = args.final_outdir.resolve()
    if workdir.parent != ROOT.resolve() or final_outdir.parent != ROOT.resolve():
        raise RuntimeError("Summary output leaves approved result root")
    if final_outdir.name != "summary_v1":
        raise RuntimeError("Unexpected final directory name")
    if not workdir.name.startswith(final_outdir.name + ".work_"):
        raise RuntimeError("Unexpected work directory name")
    if workdir.exists() or final_outdir.exists():
        raise FileExistsError("Summary work/final directory already exists")
    workdir.mkdir(parents=True)

    repeat_frames = []
    summary_frames = []
    baseline_frames = []
    for direction in DIRECTIONS:
        for split in SPLITS:
            task_dir = ROOT / direction / split
            required = (
                task_dir / "TASK_COMPLETE",
                task_dir / "baseline_metrics.tsv",
                task_dir / "group_permutation_repeats.tsv",
                task_dir / "group_permutation_summary.tsv",
                task_dir / "run_manifest.json",
            )
            if not all(path.is_file() for path in required):
                raise FileNotFoundError(f"Incomplete task: {task_dir}")
            if (task_dir / "TASK_COMPLETE").read_text().strip() != "complete":
                raise RuntimeError(f"Invalid completion marker: {task_dir}")
            manifest = json.loads((task_dir / "run_manifest.json").read_text())
            if manifest["status"] != "complete":
                raise RuntimeError(f"Invalid task manifest: {task_dir}")
            repeat_frames.append(pd.read_csv(task_dir / "group_permutation_repeats.tsv", sep="\t"))
            summary_frames.append(pd.read_csv(task_dir / "group_permutation_summary.tsv", sep="\t"))
            baseline_frames.append(pd.read_csv(task_dir / "baseline_metrics.tsv", sep="\t"))

    repeats = pd.concat(repeat_frames, ignore_index=True)
    summaries = pd.concat(summary_frames, ignore_index=True)
    baselines = pd.concat(baseline_frames, ignore_index=True)
    expected_repeat_rows = len(DIRECTIONS) * len(SPLITS) * len(MODELS) * EXPECTED_GROUPS * EXPECTED_REPEATS
    expected_summary_rows = len(DIRECTIONS) * len(SPLITS) * len(MODELS) * EXPECTED_GROUPS
    if len(repeats) != expected_repeat_rows:
        raise RuntimeError(f"Expected {expected_repeat_rows} repeat rows, found {len(repeats)}")
    if len(summaries) != expected_summary_rows:
        raise RuntimeError(f"Expected {expected_summary_rows} summary rows, found {len(summaries)}")
    if repeats.duplicated(["direction", "split", "model", "feature_group", "repeat"]).any():
        raise RuntimeError("Duplicate repeat keys")
    if summaries.duplicated(["direction", "split", "model", "feature_group"]).any():
        raise RuntimeError("Duplicate summary keys")
    if repeats.isna().any().any() or summaries.isna().any().any():
        raise RuntimeError("Missing values in group permutation outputs")

    test = summaries.loc[summaries["split"] == "test"].copy()
    test["transfer_effect_class"] = test.apply(classify, axis=1)
    test["auroc_rank"] = test.groupby(["direction", "model"])["auroc_drop_mean"].rank(
        method="first", ascending=False
    ).astype(int)
    test["auprc_rank"] = test.groupby(["direction", "model"])["auprc_drop_mean"].rank(
        method="first", ascending=False
    ).astype(int)
    test = test.sort_values(["direction", "model", "auroc_rank"])

    concordance_rows = []
    comparison_rows = []
    for direction in DIRECTIONS:
        for model in MODELS:
            val = summaries.loc[
                (summaries["direction"] == direction)
                & (summaries["model"] == model)
                & (summaries["split"] == "val")
            ].copy()
            tst = summaries.loc[
                (summaries["direction"] == direction)
                & (summaries["model"] == model)
                & (summaries["split"] == "test")
            ].copy()
            merged = val.merge(tst, on=["direction", "source_species", "target_species", "model", "feature_group", "n_features"], suffixes=("_val", "_test"), validate="one_to_one")
            merged["auroc_sign_agree"] = np.sign(merged["auroc_drop_mean_val"]) == np.sign(merged["auroc_drop_mean_test"])
            merged["auprc_sign_agree"] = np.sign(merged["auprc_drop_mean_val"]) == np.sign(merged["auprc_drop_mean_test"])
            comparison_rows.append(merged)
            concordance_rows.append(
                {
                    "direction": direction,
                    "model": model,
                    "n_groups": int(len(merged)),
                    "auroc_spearman": float(merged["auroc_drop_mean_val"].corr(merged["auroc_drop_mean_test"], method="spearman")),
                    "auprc_spearman": float(merged["auprc_drop_mean_val"].corr(merged["auprc_drop_mean_test"], method="spearman")),
                    "auroc_sign_agreement_fraction": float(merged["auroc_sign_agree"].mean()),
                    "auprc_sign_agreement_fraction": float(merged["auprc_sign_agree"].mean()),
                }
            )
    val_test = pd.concat(comparison_rows, ignore_index=True)
    concordance = pd.DataFrame(concordance_rows)

    auroc_matrix = test.pivot(
        index="feature_group", columns=["direction", "model"], values="auroc_drop_mean"
    ).reset_index()
    auroc_matrix.columns = [
        "feature_group" if col[0] == "feature_group" else f"{col[0]}__{col[1]}"
        for col in auroc_matrix.columns
    ]
    auprc_matrix = test.pivot(
        index="feature_group", columns=["direction", "model"], values="auprc_drop_mean"
    ).reset_index()
    auprc_matrix.columns = [
        "feature_group" if col[0] == "feature_group" else f"{col[0]}__{col[1]}"
        for col in auprc_matrix.columns
    ]

    atomic_tsv(baselines, workdir / "baseline_metrics_all.tsv")
    atomic_tsv(repeats, workdir / "group_permutation_repeats_all.tsv")
    atomic_tsv(summaries, workdir / "group_permutation_summary_all.tsv")
    atomic_tsv(test, workdir / "test_group_permutation_ranked.tsv")
    atomic_tsv(val_test, workdir / "validation_test_group_comparison.tsv")
    atomic_tsv(concordance, workdir / "validation_test_concordance.tsv")
    atomic_tsv(auroc_matrix, workdir / "figure3_group_auroc_drop_matrix.tsv")
    atomic_tsv(auprc_matrix, workdir / "figure3_group_auprc_drop_matrix.tsv")

    manifest = {
        "status": "complete",
        "analysis": "bidirectional_cross_species_group_permutation_rf_lr_summary_v1",
        "directions": DIRECTIONS,
        "models": MODELS,
        "splits": SPLITS,
        "n_groups": EXPECTED_GROUPS,
        "n_permutation_repeats": EXPECTED_REPEATS,
        "classification_rule": {
            "consistent_beneficial": "both AUROC and AUPRC 2.5 percentiles across 10 permutations are above zero",
            "consistent_harmful": "both AUROC and AUPRC 97.5 percentiles across 10 permutations are below zero",
            "mixed_or_weak": "otherwise",
        },
        "uncertainty_note": "permutation-repeat variability, not a genomic-block confidence interval",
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
        [{"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)} for path in files]
    )
    atomic_tsv(output_manifest, workdir / "output_manifest.tsv")
    (workdir / "RESULT_COMPLETE").write_text("complete\n")
    os.replace(workdir, final_outdir)
    print(test[["direction", "model", "auroc_rank", "feature_group", "auroc_drop_mean", "auprc_drop_mean", "transfer_effect_class"]].to_string(index=False), flush=True)
    print(f"SUMMARY_DONE\t{final_outdir}", flush=True)


if __name__ == "__main__":
    main()
