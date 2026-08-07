#!/usr/bin/env python3
"""Plot separate CNN ROC and PR 2x2 within/cross-species curve matrices."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from bacterial_cnn_within_cross_matrix_mean_score_v1 import (
    SEEDS,
    check_reference,
    load_cross,
    load_within,
)


ANALYSIS_ROOT = Path(
    "/data/szhao_data/03_Bacterial/species/bsubtilis/results/"
    "cross_species_prediction/cnn_within_cross_matrix_mean_score_v1"
)
METRICS_PATH = ANALYSIS_ROOT / "cnn_performance_matrix_metrics.tsv"
CI_PATH = ANALYSIS_ROOT / "block_bootstrap_ci.tsv"
FIGURE_ROOT = ANALYSIS_ROOT / "figures"
FINAL_OUTDIR = FIGURE_ROOT / "roc_pr_curves_compact_v3"

ROW_ORDER = ("bsubtilis", "ecoli")
COLUMN_ORDER = ("ecoli", "bsubtilis")
SPECIES_LABEL = {"ecoli": "E. coli", "bsubtilis": "B. subtilis"}
WITHIN_COLOR = "#1D5D88"
TRANSFER_COLOR = "#D96559"
RANDOM_COLOR = "#7B8582"


def atomic_json(payload: dict, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def load_frames() -> dict[tuple[str, str], pd.DataFrame]:
    frames = {
        ("ecoli", "ecoli"): load_within("ecoli"),
        ("bsubtilis", "bsubtilis"): load_within("bsubtilis"),
    }
    frames.update(load_cross())
    for test_species in ("ecoli", "bsubtilis"):
        within = frames[(test_species, test_species)].sort_values("window_id").reset_index(drop=True)
        transfer_train = "bsubtilis" if test_species == "ecoli" else "ecoli"
        transfer = frames[(transfer_train, test_species)].sort_values("window_id").reset_index(drop=True)
        check_reference(within, transfer, f"curve target {test_species}")
    return frames


def validate_summary(metrics: pd.DataFrame, ci: pd.DataFrame) -> None:
    expected_cells = {(train, test) for train in COLUMN_ORDER for test in ROW_ORDER}
    observed_cells = set(zip(metrics["train_species"], metrics["test_species"]))
    if observed_cells != expected_cells or len(metrics) != 4:
        raise RuntimeError("Formal metric table does not contain exactly four expected cells")
    if set(metrics["aggregation"]) != {"mean_score_seeds42_1_2"}:
        raise RuntimeError("Curve matrix requires the consistent mean-score ensemble")
    needed_ci = ci.loc[ci["metric"].isin(["auroc", "auprc"])]
    if len(needed_ci) != 8:
        raise RuntimeError("Expected AUROC/AUPRC CIs for all four cells")
    if set(zip(needed_ci["train_species"], needed_ci["test_species"])) != expected_cells:
        raise RuntimeError("CI cells do not match formal metric cells")
    if set(needed_ci["bootstrap_unit"]) != {"target_genomic_block50kb"}:
        raise RuntimeError("Unexpected bootstrap unit")
    if set(needed_ci["bootstrap_replicates"].astype(int)) != {1000}:
        raise RuntimeError("Expected 1,000 block-bootstrap replicates")


def summary_values(
    metrics: pd.DataFrame,
    ci: pd.DataFrame,
    train_species: str,
    test_species: str,
    metric: str,
) -> tuple[float, float, float, float, int]:
    metric_row = metrics.loc[
        (metrics["train_species"] == train_species)
        & (metrics["test_species"] == test_species)
    ]
    ci_row = ci.loc[
        (ci["train_species"] == train_species)
        & (ci["test_species"] == test_species)
        & (ci["metric"] == metric)
    ]
    if len(metric_row) != 1 or len(ci_row) != 1:
        raise RuntimeError(f"Missing summary for {train_species}->{test_species}, {metric}")
    row = metric_row.iloc[0]
    interval = ci_row.iloc[0]
    return (
        float(row[metric]),
        float(interval["ci_lower_2.5pct"]),
        float(interval["ci_upper_97.5pct"]),
        float(row["prevalence"]),
        int(row["n"]),
    )


def validate_curve_metric(frame: pd.DataFrame, metric: str, expected: float) -> None:
    y_true = frame["y_true"].astype(np.int8).to_numpy()
    score = frame["score"].astype(float).to_numpy()
    observed = (
        float(roc_auc_score(y_true, score))
        if metric == "auroc"
        else float(average_precision_score(y_true, score))
    )
    if not np.isclose(observed, expected, rtol=0, atol=1e-12):
        raise RuntimeError(f"Curve metric mismatch: observed={observed}, expected={expected}")


def plot_matrix(
    frames: dict[tuple[str, str], pd.DataFrame],
    metrics: pd.DataFrame,
    ci: pd.DataFrame,
    kind: str,
    output_path: Path,
) -> None:
    is_roc = kind == "roc"
    metric = "auroc" if is_roc else "auprc"
    metric_label = "AUROC" if is_roc else "AUPRC"
    title = (
        "CNN within- and cross-species ROC curves"
        if is_roc
        else "CNN within- and cross-species precision–recall curves"
    )
    x_label = "False-positive rate" if is_roc else "Recall"
    y_label = "True-positive rate" if is_roc else "Precision"

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 13,
            "axes.linewidth": 1.0,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.13, right=0.965, bottom=0.13, top=0.78, wspace=0.22, hspace=0.30)

    for row_index, test_species in enumerate(ROW_ORDER):
        for column_index, train_species in enumerate(COLUMN_ORDER):
            ax = axes[row_index, column_index]
            frame = frames[(train_species, test_species)]
            y_true = frame["y_true"].astype(np.int8).to_numpy()
            score = frame["score"].astype(float).to_numpy()
            point, lower, upper, prevalence, n_test = summary_values(
                metrics, ci, train_species, test_species, metric
            )
            validate_curve_metric(frame, metric, point)

            within = train_species == test_species
            curve_color = WITHIN_COLOR if within else TRANSFER_COLOR
            evaluation_label = "Within species" if within else "Zero-shot transfer"
            if is_roc:
                x_curve, y_curve, _ = roc_curve(y_true, score)
                ax.plot((0, 1), (0, 1), color=RANDOM_COLOR, linewidth=1.2, linestyle=(0, (4, 3)))
            else:
                precision, recall, _ = precision_recall_curve(y_true, score)
                x_curve, y_curve = recall, precision
                ax.axhline(prevalence, color=RANDOM_COLOR, linewidth=1.2, linestyle=(0, (4, 3)))
            ax.plot(x_curve, y_curve, color=curve_color, linewidth=2.8)

            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks((0, 0.25, 0.50, 0.75, 1.00))
            ax.set_yticks((0, 0.25, 0.50, 0.75, 1.00))
            ax.grid(color="#DCE3E0", linewidth=0.7, alpha=0.7)
            ax.set_axisbelow(True)
            ax.set_xlabel(x_label, fontweight="bold", labelpad=7)
            ax.set_ylabel(y_label, fontweight="bold", labelpad=7)

            direction = f"{SPECIES_LABEL[train_species]} → {SPECIES_LABEL[test_species]}"
            annotation = (
                f"{direction}\n"
                f"{evaluation_label}\n"
                f"{metric_label} = {point:.3f}  (95% CI {lower:.3f}–{upper:.3f})\n"
                f"n = {n_test:,}"
            )
            if not is_roc:
                annotation += f"; baseline = {prevalence:.3f}"
            ax.text(
                0.04,
                0.96,
                annotation,
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=10.6,
                linespacing=1.28,
                color="#17201E",
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.88, "edgecolor": "none"},
            )

    for column_index, train_species in enumerate(COLUMN_ORDER):
        axes[0, column_index].set_title(
            f"Training model: {SPECIES_LABEL[train_species]}",
            fontsize=16,
            fontweight="bold",
            pad=13,
        )
    row_centers = (0.625, 0.295)
    for center, test_species in zip(row_centers, ROW_ORDER):
        fig.text(
            0.035,
            center,
            f"Test set\n{SPECIES_LABEL[test_species]}",
            ha="center",
            va="center",
            rotation=90,
            fontsize=15,
            fontweight="bold",
            color="#17201E",
        )

    random_label = "Random ROC" if is_roc else "Target-prevalence baseline"
    legend_handles = [
        Line2D([0], [0], color=WITHIN_COLOR, linewidth=2.8, label="Within species"),
        Line2D([0], [0], color=TRANSFER_COLOR, linewidth=2.8, label="Zero-shot transfer"),
        Line2D([0], [0], color=RANDOM_COLOR, linewidth=1.2, linestyle=(0, (4, 3)), label=random_label),
    ]
    fig.suptitle(title, x=0.13, y=0.965, ha="left", fontsize=20, fontweight="bold", color="#17201E")
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.55, 0.895),
        ncol=3,
        fontsize=12,
        handlelength=3.0,
        columnspacing=2.0,
    )
    fig.text(
        0.13,
        0.045,
        "Mean-score CNN ensemble: seeds 42, 1 and 2; frozen block50kb + strict500 Test sets.",
        ha="left",
        fontsize=10.2,
        color="#4D5956",
    )
    fig.text(
        0.13,
        0.018,
        "95% CIs: 1,000 target 50-kb genomic-block bootstrap resamples.",
        ha="left",
        fontsize=10.2,
        color="#4D5956",
    )
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)


def plot_matrix_compact(
    frames: dict[tuple[str, str], pd.DataFrame],
    metrics: pd.DataFrame,
    ci: pd.DataFrame,
    kind: str,
    output_path: Path,
) -> None:
    """Template-inspired compact matrix: curves plus one metric label per cell."""
    is_roc = kind == "roc"
    metric = "auroc" if is_roc else "auprc"
    metric_label = "AUROC" if is_roc else "AUPRC"
    curve_color = "#2F78B7"
    within_background = "#E8F1F7"

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 10,
            "axes.linewidth": 0.8,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.9, 6.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.19, right=0.97, bottom=0.18, top=0.97, wspace=0.055, hspace=0.055)

    for row_index, test_species in enumerate(ROW_ORDER):
        for column_index, train_species in enumerate(COLUMN_ORDER):
            ax = axes[row_index, column_index]
            frame = frames[(train_species, test_species)]
            y_true = frame["y_true"].astype(np.int8).to_numpy()
            score = frame["score"].astype(float).to_numpy()
            point, _, _, prevalence, _ = summary_values(
                metrics, ci, train_species, test_species, metric
            )
            validate_curve_metric(frame, metric, point)

            within = train_species == test_species
            ax.set_facecolor(within_background if within else "white")
            if is_roc:
                x_curve, y_curve, _ = roc_curve(y_true, score)
                ax.plot((0, 1), (0, 1), color="#8A9491", linewidth=0.9, linestyle=(0, (3, 3)))
            else:
                precision, recall, _ = precision_recall_curve(y_true, score)
                x_curve, y_curve = recall, precision
                ax.axhline(prevalence, color="#8A9491", linewidth=0.9, linestyle=(0, (3, 3)))
            ax.plot(x_curve, y_curve, color=curve_color, linewidth=2.2)

            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.01)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks((0, 0.5, 1.0))
            ax.set_yticks((0, 0.5, 1.0))
            ax.tick_params(
                direction="out",
                length=3.5,
                width=0.8,
                labelbottom=row_index == 1,
                labelleft=column_index == 0,
                pad=3,
            )
            for spine in ax.spines.values():
                spine.set_color("#66716E")
                spine.set_linewidth(0.8)
            ax.text(
                0.04,
                0.96,
                f"{metric_label} = {point:.3f}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=10.5,
                fontweight="bold",
                color="#17201E",
                bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none", "pad": 1.2},
            )
            if row_index == 1:
                ax.set_xlabel("FPR" if is_roc else "Recall", labelpad=4, fontweight="bold")
            if column_index == 0:
                ax.set_ylabel("TPR" if is_roc else "Precision", labelpad=4, fontweight="bold")

    fig.canvas.draw()
    for row_index, test_species in enumerate(ROW_ORDER):
        box = axes[row_index, 0].get_position()
        fig.text(
            0.145,
            (box.y0 + box.y1) / 2,
            f"{SPECIES_LABEL[test_species]} Test",
            ha="right",
            va="center",
            fontsize=12.5,
            color="#17201E",
        )
    for column_index, train_species in enumerate(COLUMN_ORDER):
        box = axes[1, column_index].get_position()
        fig.text(
            (box.x0 + box.x1) / 2,
            0.055,
            f"{SPECIES_LABEL[train_species]} CNN",
            ha="center",
            va="center",
            rotation=32,
            fontsize=12.5,
            color="#17201E",
        )

    fig.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--final-outdir", required=True, type=Path)
    args = parser.parse_args()
    workdir = args.workdir.resolve()
    final_outdir = args.final_outdir.resolve()

    if not (ANALYSIS_ROOT / "RESULT_COMPLETE").is_file():
        raise RuntimeError("Source analysis lacks RESULT_COMPLETE")
    if final_outdir != FINAL_OUTDIR.resolve():
        raise RuntimeError("Unexpected final output directory")
    if workdir.parent != FIGURE_ROOT.resolve() or final_outdir.parent != FIGURE_ROOT.resolve():
        raise RuntimeError("Output leaves approved versioned figure root")
    if not workdir.name.startswith(final_outdir.name + ".work_"):
        raise RuntimeError("Unexpected work directory name")
    if workdir.exists() or final_outdir.exists():
        raise FileExistsError("Refusing to overwrite work/final output")
    workdir.mkdir(parents=True)

    metrics = pd.read_csv(METRICS_PATH, sep="\t")
    ci = pd.read_csv(CI_PATH, sep="\t")
    validate_summary(metrics, ci)
    frames = load_frames()

    roc_path = workdir / "cnn_roc_curve_matrix.png"
    pr_path = workdir / "cnn_pr_curve_matrix.png"
    plot_matrix_compact(frames, metrics, ci, "roc", roc_path)
    plot_matrix_compact(frames, metrics, ci, "pr", pr_path)
    atomic_json(
        {
            "status": "complete",
            "figure": "cnn_roc_pr_curve_matrices_compact_v3",
            "core_conclusion": "within-species prediction is strongest; transfer is above random and directionally asymmetric",
            "aggregation": "mean_score_seeds42_1_2",
            "seeds": list(SEEDS),
            "split": "frozen_test_block50kb_strict500",
            "bootstrap_replicates": 1000,
            "bootstrap_unit": "target_genomic_block50kb",
            "source_metrics": str(METRICS_PATH),
            "source_ci": str(CI_PATH),
            "outputs": [roc_path.name, pr_path.name],
            "output_format": "PNG only",
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        workdir / "figure_manifest.json",
    )
    (workdir / "PLOT_COMPLETE").write_text("complete\n")
    os.replace(workdir, final_outdir)
    print(f"ROC_PNG\t{final_outdir / roc_path.name}")
    print(f"PR_PNG\t{final_outdir / pr_path.name}")
    print(f"PLOT_DONE\t{final_outdir}")


if __name__ == "__main__":
    main()
