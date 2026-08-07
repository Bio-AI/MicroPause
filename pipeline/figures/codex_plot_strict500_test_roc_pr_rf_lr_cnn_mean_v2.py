#!/usr/bin/env python3

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


ROOT = Path(__file__).resolve().parent
if os.environ.get("PAUSING_SERVER") == "1":
    BASE = Path("/data/szhao_data/03_Bacterial")
    OUTPUT_DIR = BASE / "results/model_comparison/strict500_test_curves_rf_lr_cnn_mean_v2"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT = OUTPUT_DIR / "strict500_test_roc_pr_rf_lr_cnn_mean.png"
    FILES = {
        "LR": (
            BASE / "results/model_lr/full_feature_l2_strict500_seed42_v1/predictions_all_splits.tsv",
            "lr_score",
        ),
        "RF": (
            BASE / "results/model_rf/full_feature_rf_v2_dnashape_seed42_strict500/predictions_all_splits.tsv",
            "rf_score",
        ),
        "CNN seed 42": (
            BASE / "results/model_cnn/seqonly201_strict500_seed42_v1/predictions_all_splits.tsv",
            "cnn_score",
        ),
        "CNN seed 1": (
            BASE / "results/model_cnn/seqonly201_strict500_seed1_v1/predictions_all_splits.tsv",
            "cnn_score",
        ),
        "CNN seed 2": (
            BASE / "results/model_cnn/seqonly201_strict500_seed2_v1/predictions_all_splits.tsv",
            "cnn_score",
        ),
    }
else:
    DATA = ROOT / "mean_curve_data"
    OUTPUT = ROOT / "strict500_test_roc_pr_rf_lr_cnn_mean.png"
    FILES = {
        "LR": (DATA / "lr_predictions.tsv", "lr_score"),
        "RF": (DATA / "rf_predictions.tsv", "rf_score"),
        "CNN seed 42": (DATA / "cnn_seed42.tsv", "cnn_score"),
        "CNN seed 1": (DATA / "cnn_seed1.tsv", "cnn_score"),
        "CNN seed 2": (DATA / "cnn_seed2.tsv", "cnn_score"),
    }

EXPECTED_TEST_N = 10465
COLORS = {"LR": "#6B7280", "RF": "#3B6FB6", "CNN": "#D45A54"}


def read_test(path: Path, score_column: str) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t")
    label_column = "y_true" if "y_true" in frame.columns else "y_binary"
    required = {"window_id", "split", label_column, score_column}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"Missing columns in {path}: {sorted(missing)}")
    frame = frame.loc[
        frame["split"] == "test", ["window_id", label_column, score_column]
    ].copy()
    frame = frame.rename(columns={label_column: "y_true", score_column: "score"})
    if len(frame) != EXPECTED_TEST_N:
        raise RuntimeError(f"Expected {EXPECTED_TEST_N} test rows, got {len(frame)}")
    if frame["window_id"].duplicated().any():
        raise RuntimeError(f"Duplicate window IDs in {path}")
    return frame.set_index("window_id").sort_index()


def mean_roc(y_true: np.ndarray, scores: list[np.ndarray]):
    grid = np.linspace(0.0, 1.0, 1001)
    curves = []
    for score in scores:
        fpr, tpr, _ = roc_curve(y_true, score)
        interp = np.interp(grid, fpr, tpr)
        interp[0] = 0.0
        interp[-1] = 1.0
        curves.append(interp)
    curves = np.vstack(curves)
    return grid, curves.mean(axis=0), curves.std(axis=0, ddof=1)


def mean_pr(y_true: np.ndarray, scores: list[np.ndarray]):
    grid = np.linspace(0.0, 1.0, 1001)
    curves = []
    for score in scores:
        precision, recall, _ = precision_recall_curve(y_true, score)
        recall = recall[::-1]
        precision = precision[::-1]
        curves.append(np.interp(grid, recall, precision))
    curves = np.vstack(curves)
    return grid, curves.mean(axis=0), curves.std(axis=0, ddof=1)


def main():
    frames = {name: read_test(*spec) for name, spec in FILES.items()}
    reference = frames["RF"]
    for name, frame in frames.items():
        if not reference.index.equals(frame.index):
            raise RuntimeError(f"Window IDs differ for {name}")
        if not np.array_equal(reference["y_true"].to_numpy(), frame["y_true"].to_numpy()):
            raise RuntimeError(f"Labels differ for {name}")

    y_true = reference["y_true"].astype(int).to_numpy()
    lr_score = frames["LR"]["score"].astype(float).to_numpy()
    rf_score = frames["RF"]["score"].astype(float).to_numpy()
    cnn_scores = [
        frames[name]["score"].astype(float).to_numpy()
        for name in ("CNN seed 42", "CNN seed 1", "CNN seed 2")
    ]

    cnn_aurocs = np.array([roc_auc_score(y_true, score) for score in cnn_scores])
    cnn_auprcs = np.array([average_precision_score(y_true, score) for score in cnn_scores])
    lr_auroc = roc_auc_score(y_true, lr_score)
    lr_auprc = average_precision_score(y_true, lr_score)
    rf_auroc = roc_auc_score(y_true, rf_score)
    rf_auprc = average_precision_score(y_true, rf_score)

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.2,
            "axes.linewidth": 0.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
        }
    )

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(7.0, 3.15))

    for score, color, label in (
        (lr_score, COLORS["LR"], f"L2 LR (AUROC={lr_auroc:.3f})"),
        (rf_score, COLORS["RF"], f"RF (AUROC={rf_auroc:.3f})"),
    ):
        fpr, tpr, _ = roc_curve(y_true, score)
        ax_roc.plot(fpr, tpr, color=color, linewidth=1.65, label=label)

    fpr_grid, mean_tpr, sd_tpr = mean_roc(y_true, cnn_scores)
    ax_roc.fill_between(
        fpr_grid,
        np.clip(mean_tpr - sd_tpr, 0, 1),
        np.clip(mean_tpr + sd_tpr, 0, 1),
        color=COLORS["CNN"],
        alpha=0.13,
        linewidth=0,
    )
    ax_roc.plot(
        fpr_grid,
        mean_tpr,
        color=COLORS["CNN"],
        linewidth=1.8,
        label=f"CNN mean (AUROC={cnn_aurocs.mean():.3f})",
    )
    ax_roc.plot([0, 1], [0, 1], "--", color="#A3A3A3", linewidth=0.8, label="Chance")
    ax_roc.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        xlim=(0, 1),
        ylim=(0, 1.01),
        title="ROC curve",
    )
    ax_roc.set_xticks(np.linspace(0, 1, 6))
    ax_roc.set_yticks(np.linspace(0, 1, 6))
    ax_roc.legend(loc="lower right", handlelength=2.3)

    for score, color, label in (
        (lr_score, COLORS["LR"], f"L2 LR (AUPRC={lr_auprc:.3f})"),
        (rf_score, COLORS["RF"], f"RF (AUPRC={rf_auprc:.3f})"),
    ):
        precision, recall, _ = precision_recall_curve(y_true, score)
        ax_pr.plot(recall, precision, color=color, linewidth=1.65, label=label)

    recall_grid, mean_precision, sd_precision = mean_pr(y_true, cnn_scores)
    ax_pr.fill_between(
        recall_grid,
        np.clip(mean_precision - sd_precision, 0, 1),
        np.clip(mean_precision + sd_precision, 0, 1),
        color=COLORS["CNN"],
        alpha=0.13,
        linewidth=0,
    )
    ax_pr.plot(
        recall_grid,
        mean_precision,
        color=COLORS["CNN"],
        linewidth=1.8,
        label=f"CNN mean (AUPRC={cnn_auprcs.mean():.3f})",
    )
    prevalence = float(np.mean(y_true))
    ax_pr.axhline(
        prevalence,
        linestyle="--",
        color="#A3A3A3",
        linewidth=0.8,
        label=f"Baseline={prevalence:.3f}",
    )
    ax_pr.set(
        xlabel="Recall",
        ylabel="Precision",
        xlim=(0, 1),
        ylim=(0, 1.01),
        title="Precision-recall curve",
    )
    ax_pr.set_xticks(np.linspace(0, 1, 6))
    ax_pr.set_yticks(np.linspace(0, 1, 6))
    ax_pr.legend(loc="lower left", handlelength=2.3)

    for panel, axis in zip(("a", "b"), (ax_roc, ax_pr)):
        axis.text(-0.17, 1.06, panel, transform=axis.transAxes, fontsize=8.5, fontweight="bold")

    fig.tight_layout(w_pad=2.4)
    fig.savefig(OUTPUT, dpi=300, bbox_inches="tight", facecolor="white")

    print(f"output={OUTPUT}")
    print(f"test_n={len(y_true)} positive={int(y_true.sum())} negative={int((y_true == 0).sum())}")
    print(f"LR AUROC={lr_auroc:.6f} AUPRC={lr_auprc:.6f}")
    print(f"RF AUROC={rf_auroc:.6f} AUPRC={rf_auprc:.6f}")
    print(
        "CNN AUROC mean+/-SD="
        f"{cnn_aurocs.mean():.6f}+/-{cnn_aurocs.std(ddof=1):.6f}"
    )
    print(
        "CNN AUPRC mean+/-SD="
        f"{cnn_auprcs.mean():.6f}+/-{cnn_auprcs.std(ddof=1):.6f}"
    )


if __name__ == "__main__":
    main()
