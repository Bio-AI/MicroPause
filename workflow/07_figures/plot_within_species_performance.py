#!/usr/bin/env python3
"""Render the independent Figure 2 within-species performance panels.

The script reads frozen strict500 Test-set source tables only.  It creates five
stand-alone panels: ROC and precision-recall curves for each species, plus a
compact Test-AUROC comparison across models.  CNN curves and point estimates
use the mean of the three formal initialisation seeds.  The summary panel uses
one filled point per model-by-species estimate; seed dispersion remains in the
accompanying source-data table rather than being drawn selectively for CNN.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SPECIES = {
    "ecoli": {
        "label": r"$E.\ coli$",
        "display": "E. coli",
        "color_light": "#A8C1DA",
        "color_mid": "#4C78A8",
        "color_dark": "#24547A",
    },
    "bsubtilis": {
        "label": r"$B.\ subtilis$",
        "display": "B. subtilis",
        "color_light": "#E5AAA4",
        "color_mid": "#C44E52",
        "color_dark": "#8F3438",
    },
}
MODEL_ORDER = ("LR", "RF", "CNN")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    return parser.parse_args()


def require_regular_file(path: Path) -> None:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Expected a regular file: {path}")


def require_completion_marker(comparison_dir: Path) -> None:
    for name in ("SOURCE_DATA_COMPLETE", "FIGURE_COMPLETE"):
        path = comparison_dir / name
        if path.is_file() and not path.is_symlink():
            value = path.read_text(encoding="utf-8").strip().lower()
            if value in {"done", "pass", "complete"}:
                return
    raise RuntimeError(f"No valid source-data completion marker in {comparison_dir}")


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.4,
            "ytick.labelsize": 6.4,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def read_species_inputs(model_root: Path, species: str) -> dict[str, pd.DataFrame]:
    comparison_dir = model_root / species / "comparison"
    cnn_summary = model_root / species / "cnn" / "summary" / "mean_sd_summary.tsv"
    roc_path = comparison_dir / "source_data_roc_curves.tsv"
    pr_path = comparison_dir / "source_data_pr_curves.tsv"
    metrics_path = comparison_dir / "source_data_test_metrics.tsv"
    for path in (roc_path, pr_path, metrics_path, cnn_summary):
        require_regular_file(path)
    require_completion_marker(comparison_dir)

    metrics = pd.read_csv(metrics_path, sep="\t")
    cnn = pd.read_csv(cnn_summary, sep="\t")
    test_cnn = cnn.loc[cnn["split"].astype(str).eq("test")].copy()
    if set(test_cnn["metric"].astype(str)) < {"auroc", "auprc"}:
        raise ValueError(f"Missing CNN Test metrics for {species}")
    if metrics["n"].nunique() != 1 or metrics["positive"].nunique() != 1 or metrics["negative"].nunique() != 1:
        raise ValueError(f"Inconsistent Test counts in {metrics_path}")

    return {
        "roc": pd.read_csv(roc_path, sep="\t"),
        "pr": pd.read_csv(pr_path, sep="\t"),
        "metrics": metrics,
        "cnn": test_cnn,
        "input_paths": pd.DataFrame(
            {
                "role": ["roc_curves", "pr_curves", "test_metrics", "cnn_seed_summary"],
                "path": [str(roc_path), str(pr_path), str(metrics_path), str(cnn_summary)],
            }
        ),
    }


def metric_estimates(species: str, payload: dict[str, pd.DataFrame]) -> pd.DataFrame:
    metrics = payload["metrics"]
    cnn = payload["cnn"].set_index("metric")
    records: list[dict[str, object]] = []
    for model in ("LR", "RF"):
        row = metrics.loc[metrics["model"].astype(str).eq(model)]
        if len(row) != 1:
            raise ValueError(f"Expected one {species} {model} Test row")
        row = row.iloc[0]
        for metric in ("auroc", "auprc"):
            records.append(
                {
                    "species": species,
                    "species_display": SPECIES[species]["display"],
                    "model": model,
                    "metric": metric,
                    "estimate": float(row[metric]),
                    "seed_sd": np.nan,
                    "seed_values": "",
                    "n_seeds": 1,
                    "test_n": int(row["n"]),
                    "test_positive": int(row["positive"]),
                    "test_negative": int(row["negative"]),
                }
            )
    reference = metrics.iloc[0]
    for metric in ("auroc", "auprc"):
        row = cnn.loc[metric]
        records.append(
            {
                "species": species,
                "species_display": SPECIES[species]["display"],
                "model": "CNN",
                "metric": metric,
                "estimate": float(row["mean"]),
                "seed_sd": float(row["sd"]),
                "seed_values": str(row["values_seed42_1_2"]),
                "n_seeds": int(row["n_seeds"]),
                "test_n": int(reference["n"]),
                "test_positive": int(reference["positive"]),
                "test_negative": int(reference["negative"]),
            }
        )
    return pd.DataFrame(records)


def curve_source(species: str, table: pd.DataFrame, curve_kind: str) -> pd.DataFrame:
    if curve_kind == "roc":
        x_col, response = "fpr", "tpr"
    elif curve_kind == "pr":
        x_col, response = "recall", "precision"
    else:
        raise ValueError(curve_kind)
    required = [x_col, f"lr_{response}", f"rf_{response}", f"cnn_mean_{response}"]
    missing = set(required) - set(table.columns)
    if missing:
        raise ValueError(f"Missing {curve_kind} columns: {sorted(missing)}")
    records: list[pd.DataFrame] = []
    for model, column in (("LR", f"lr_{response}"), ("RF", f"rf_{response}"), ("CNN", f"cnn_mean_{response}")):
        part = table.loc[:, [x_col, column]].copy()
        part.columns = ["x", "y"]
        part.insert(0, "model", model)
        part.insert(0, "species", species)
        part.insert(2, "curve", curve_kind)
        records.append(part)
    return pd.concat(records, ignore_index=True)


def plot_roc(source: pd.DataFrame, estimates: pd.DataFrame, species: str, output_base: Path) -> None:
    palette = SPECIES[species]
    colors = {"LR": palette["color_light"], "RF": palette["color_mid"], "CNN": palette["color_dark"]}
    labels = {
        model: f"{model} ({estimates.loc[(estimates['model'] == model) & (estimates['metric'] == 'auroc'), 'estimate'].iloc[0]:.3f})"
        for model in MODEL_ORDER
    }
    fig, ax = plt.subplots(figsize=(2.35, 2.05))
    for model in MODEL_ORDER:
        part = source.loc[source["model"].eq(model)]
        ax.plot(part["x"], part["y"], color=colors[model], linewidth=1.0, label=labels[model])
    ax.plot([0, 1], [0, 1], color="#A7A7A7", linewidth=0.6, linestyle=(0, (2.5, 2.5)), zorder=0)
    # Keep the probability scale explicit while leaving visual clearance beyond 1.0.
    ax.set_xlim(0, 1.04)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 0.5, 1.0])
    ax.text(0.04, 0.95, SPECIES[species]["label"], transform=ax.transAxes, ha="left", va="top", fontsize=6.8)
    ax.legend(loc="lower right", fontsize=5.4, handlelength=1.35, handletextpad=0.35, borderaxespad=0.35)
    ax.tick_params(direction="out", width=0.7, length=2.5)
    fig.subplots_adjust(left=0.23, right=0.98, bottom=0.22, top=0.87)
    fig.savefig(output_base.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(output_base.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def plot_pr(source: pd.DataFrame, estimates: pd.DataFrame, species: str, output_base: Path) -> None:
    palette = SPECIES[species]
    colors = {"LR": palette["color_light"], "RF": palette["color_mid"], "CNN": palette["color_dark"]}
    labels = {
        model: f"{model} ({estimates.loc[(estimates['model'] == model) & (estimates['metric'] == 'auprc'), 'estimate'].iloc[0]:.3f})"
        for model in MODEL_ORDER
    }
    prevalence = estimates.loc[(estimates["model"] == "LR") & (estimates["metric"] == "auprc"), "test_positive"].iloc[0] / estimates.loc[(estimates["model"] == "LR") & (estimates["metric"] == "auprc"), "test_n"].iloc[0]
    fig, ax = plt.subplots(figsize=(2.35, 2.05))
    for model in MODEL_ORDER:
        part = source.loc[source["model"].eq(model)]
        ax.plot(part["x"], part["y"], color=colors[model], linewidth=1.0, label=labels[model])
    ax.axhline(prevalence, color="#A7A7A7", linewidth=0.6, linestyle=(0, (2.5, 2.5)), zorder=0)
    # Keep the probability scale explicit while leaving visual clearance beyond 1.0.
    ax.set_xlim(0, 1.04)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 0.5, 1.0])
    ax.text(0.96, 0.95, SPECIES[species]["label"], transform=ax.transAxes, ha="right", va="top", fontsize=6.8)
    ax.legend(loc="lower left", fontsize=5.4, handlelength=1.35, handletextpad=0.35, borderaxespad=0.35)
    ax.tick_params(direction="out", width=0.7, length=2.5)
    fig.subplots_adjust(left=0.23, right=0.98, bottom=0.22, top=0.87)
    fig.savefig(output_base.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(output_base.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def plot_auroc_summary(estimates: pd.DataFrame, output_base: Path) -> None:
    table = estimates.loc[estimates["metric"].eq("auroc")].copy()
    fig, ax = plt.subplots(figsize=(2.85, 2.05))
    x = np.arange(len(MODEL_ORDER), dtype=float)
    offsets = {"ecoli": -0.10, "bsubtilis": 0.10}
    colors = {species: SPECIES[species]["color_mid"] for species in SPECIES}
    for species in ("ecoli", "bsubtilis"):
        part = table.loc[table["species"].eq(species)].set_index("model").loc[list(MODEL_ORDER)]
        positions = x + offsets[species]
        for position, (model, row) in zip(positions, part.iterrows()):
            ax.scatter(position, row["estimate"], s=20, facecolor=colors[species], edgecolor=colors[species], zorder=3)
    ax.set_xlim(-0.38, 2.38)
    ax.set_ylim(0.80, 0.90)
    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_ORDER)
    ax.set_ylabel("Test AUROC")
    ax.text(0.02, 0.96, SPECIES["ecoli"]["label"], color=colors["ecoli"], transform=ax.transAxes, ha="left", va="top", fontsize=6.4)
    ax.text(0.02, 0.86, SPECIES["bsubtilis"]["label"], color=colors["bsubtilis"], transform=ax.transAxes, ha="left", va="top", fontsize=6.4)
    ax.tick_params(direction="out", width=0.7, length=2.5)
    fig.subplots_adjust(left=0.21, right=0.98, bottom=0.23, top=0.96)
    fig.savefig(output_base.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(output_base.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if not args.model_root.is_dir() or args.model_root.is_symlink():
        raise NotADirectoryError(args.model_root)
    if args.work_dir.exists() or args.work_dir.is_symlink():
        raise FileExistsError(args.work_dir)
    apply_style()

    payloads = {species: read_species_inputs(args.model_root, species) for species in SPECIES}
    estimates = pd.concat([metric_estimates(species, payloads[species]) for species in SPECIES], ignore_index=True)
    roc = pd.concat([curve_source(species, payloads[species]["roc"], "roc") for species in SPECIES], ignore_index=True)
    pr = pd.concat([curve_source(species, payloads[species]["pr"], "pr") for species in SPECIES], ignore_index=True)

    args.work_dir.mkdir(parents=True)
    estimates.to_csv(args.work_dir / "f2_test_metric_source.tsv", sep="\t", index=False)
    roc.to_csv(args.work_dir / "f2_roc_curve_source.tsv", sep="\t", index=False)
    pr.to_csv(args.work_dir / "f2_precision_recall_curve_source.tsv", sep="\t", index=False)
    for species in SPECIES:
        species_estimates = estimates.loc[estimates["species"].eq(species)]
        plot_roc(roc.loc[roc["species"].eq(species)], species_estimates, species, args.work_dir / f"f2_{'1' if species == 'ecoli' else '3'}_{species}_roc")
        plot_pr(pr.loc[pr["species"].eq(species)], species_estimates, species, args.work_dir / f"f2_{'2' if species == 'ecoli' else '4'}_{species}_precision_recall")
    plot_auroc_summary(estimates, args.work_dir / "f2_5_test_auroc_by_model")

    input_manifest = pd.concat([payloads[species]["input_paths"] for species in SPECIES], ignore_index=True)
    input_manifest["sha256"] = input_manifest["path"].map(lambda item: sha256(Path(item)))
    input_manifest.to_csv(args.work_dir / "figure2_input_manifest.tsv", sep="\t", index=False)
    assets = sorted(path.name for path in args.work_dir.iterdir() if path.is_file() and path.suffix in {".png", ".pdf", ".tsv"})
    pd.DataFrame({"asset": assets}).to_csv(args.work_dir / "figure2_asset_manifest.tsv", sep="\t", index=False)
    metadata = {
        "figure": "Figure 2",
        "panels": ["F2-1", "F2-2", "F2-3", "F2-4", "F2-5"],
        "design": "five independent panels; no composite figure",
        "dataset": "201-bp shared-summit positives and matched negatives; block50kb + strict500 frozen Test split",
        "models": {"LR": "seed 42", "RF": "seed 42", "CNN": "mean of seeds 42, 1, 2"},
        "curves": "CNN curve is the pointwise mean of three seed-specific curves on a common 1,001-point grid",
        "axis_convention": "ROC and precision-recall panels retain 0.0, 0.5 and 1.0 x-axis ticks; the displayed x range extends to 1.04 to keep the 1.0 tick clear of the panel edge.",
        "summary": "Each point is one Test AUROC estimate: LR and RF use formal seed 42, while CNN uses the mean of formal seeds 42, 1 and 2. CNN seed dispersion is retained in the source-data table and is not drawn selectively in the panel.",
        "exports": ["PNG", "PDF"],
    }
    (args.work_dir / "plot_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (args.work_dir / "PLOT_COMPLETE").write_text("PASS\n", encoding="utf-8")


if __name__ == "__main__":
    main()
