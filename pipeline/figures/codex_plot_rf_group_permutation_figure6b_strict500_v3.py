#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageStat


FRIENDLY_NAMES = {
    "DNA_shape_DNAshapeR": "DNA shape",
    "positional_nucleotide": "Positional nucleotide",
    "stacking_energy": "Stacking energy",
    "RNA_DNA_hybrid_approx": "RNA-DNA hybrid",
    "RNA_hairpin_MFE": "RNA hairpin / MFE",
    "G4_features_python": "G4 features",
    "kmer5": "5-mer",
    "kmer3": "3-mer",
    "kmer4": "4-mer",
    "GC_composition": "GC / composition",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot RF group permutation importance in a Figure 6B-like style."
    )
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--repeats", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    return parser.parse_args()


def validate_inputs(summary: pd.DataFrame, repeats: pd.DataFrame) -> dict:
    required_summary = {
        "feature_group",
        "n_features",
        "n_repeats",
        "baseline_auroc",
        "baseline_auprc",
        "auroc_drop_mean",
        "auroc_drop_sd",
    }
    required_repeats = {
        "feature_group",
        "repeat",
        "n_features",
        "n_test",
        "baseline_auroc",
        "baseline_auprc",
        "auroc_drop",
        "auprc_drop",
    }
    missing_summary = required_summary.difference(summary.columns)
    missing_repeats = required_repeats.difference(repeats.columns)
    if missing_summary or missing_repeats:
        raise ValueError(
            f"Missing columns. summary={sorted(missing_summary)}, "
            f"repeats={sorted(missing_repeats)}"
        )
    if summary["feature_group"].duplicated().any():
        raise ValueError("Duplicate feature groups in summary.")
    if set(summary["feature_group"]) != set(repeats["feature_group"]):
        raise ValueError("Feature-group sets differ between summary and repeats.")
    if set(summary["feature_group"]) != set(FRIENDLY_NAMES):
        raise ValueError("Unexpected feature-group set; refusing to silently omit a group.")
    if summary.isna().any().any() or repeats.isna().any().any():
        raise ValueError("Missing values detected in input tables.")

    repeat_counts = repeats.groupby("feature_group")["repeat"].nunique()
    if not (repeat_counts == 10).all():
        raise ValueError(f"Expected 10 repeats per group, found {repeat_counts.to_dict()}.")
    if repeats.duplicated(["feature_group", "repeat"]).any():
        raise ValueError("Duplicate feature_group/repeat rows detected.")

    baseline_auroc = repeats["baseline_auroc"].unique()
    baseline_auprc = repeats["baseline_auprc"].unique()
    n_test = repeats["n_test"].unique()
    if len(baseline_auroc) != 1 or len(baseline_auprc) != 1 or len(n_test) != 1:
        raise ValueError("Baseline metrics or test-set size are not constant.")

    recomputed = repeats.groupby("feature_group")["auroc_drop"].agg(["mean", "std"])
    joined = summary.set_index("feature_group").join(
        recomputed.rename(columns={"mean": "repeat_mean", "std": "repeat_sd"})
    )
    if not np.allclose(joined["auroc_drop_mean"], joined["repeat_mean"], atol=1e-12):
        raise ValueError("Summary means do not match repeat-level values.")
    if not np.allclose(joined["auroc_drop_sd"], joined["repeat_sd"], atol=1e-12):
        raise ValueError("Summary SDs do not match repeat-level values.")

    return {
        "n_groups": int(summary.shape[0]),
        "repeats_per_group": 10,
        "n_test": int(n_test[0]),
        "baseline_auroc": float(baseline_auroc[0]),
        "baseline_auprc": float(baseline_auprc[0]),
    }


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def add_boxplot(
    ax: plt.Axes,
    values: list[np.ndarray],
    colors: list[str],
    positions: np.ndarray,
) -> None:
    box = ax.boxplot(
        values,
        positions=positions,
        vert=False,
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        whis=1.5,
        medianprops={"color": "#202124", "linewidth": 1.0},
        whiskerprops={"color": "#4B5563", "linewidth": 0.8},
        capprops={"color": "#4B5563", "linewidth": 0.8},
    )
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_edgecolor("#3F4850")
        patch.set_linewidth(0.8)
        patch.set_alpha(0.72)

    offsets = np.linspace(-0.16, 0.16, 10)
    for y, group_values, color in zip(positions, values, colors):
        ax.scatter(
            group_values,
            y + offsets,
            s=10,
            color=color,
            edgecolor="white",
            linewidth=0.25,
            zorder=3,
            alpha=0.95,
        )
        ax.scatter(
            np.mean(group_values),
            y,
            marker="D",
            s=17,
            color="#202124",
            edgecolor="white",
            linewidth=0.35,
            zorder=4,
        )


def create_figure(summary: pd.DataFrame, repeats: pd.DataFrame, meta: dict) -> plt.Figure:
    ordered = summary.sort_values("auroc_drop_mean", ascending=False).reset_index(drop=True)
    groups = ordered["feature_group"].tolist()
    positions = np.arange(len(groups))
    values = [
        repeats.loc[repeats["feature_group"] == group]
        .sort_values("repeat")["auroc_drop"]
        .to_numpy()
        for group in groups
    ]
    colors = [
        "#C7555D" if group == "DNA_shape_DNAshapeR"
        else "#3B7897" if group == "positional_nucleotide"
        else "#AAB3BA"
        for group in groups
    ]
    labels = [
        f"{FRIENDLY_NAMES[group]}  ({int(ordered.loc[i, 'n_features'])})"
        for i, group in enumerate(groups)
    ]

    fig = plt.figure(figsize=(7.2, 4.7))
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=[4.2, 1.5],
        wspace=0.05,
        left=0.29,
        right=0.96,
        bottom=0.14,
        top=0.86,
    )
    ax_low = fig.add_subplot(grid[0, 0])
    ax_high = fig.add_subplot(grid[0, 1], sharey=ax_low)

    add_boxplot(ax_low, values, colors, positions)
    add_boxplot(ax_high, values, colors, positions)

    ax_low.set_xlim(-0.0025, 0.036)
    ax_high.set_xlim(0.196, 0.215)
    ax_low.axvline(0, color="#7A7A7A", linewidth=0.8, linestyle=(0, (2, 2)))
    ax_low.set_yticks(positions)
    ax_low.set_yticklabels(labels)
    ax_low.invert_yaxis()
    ax_high.tick_params(axis="y", left=False, labelleft=False)
    ax_low.spines["right"].set_visible(False)
    ax_high.spines["left"].set_visible(False)
    ax_high.spines["right"].set_visible(False)
    ax_high.tick_params(axis="y", right=False)

    for ax in (ax_low, ax_high):
        ax.grid(axis="x", color="#E5E7EB", linewidth=0.55)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=3, width=0.7)
        ax.tick_params(axis="y", length=0)

    diagonal = 0.012
    kwargs_low = dict(
        transform=ax_low.transAxes,
        color="#202124",
        clip_on=False,
        linewidth=0.8,
    )
    ax_low.plot((1 - diagonal, 1 + diagonal), (-diagonal, +diagonal), **kwargs_low)
    ax_low.plot((1 - diagonal, 1 + diagonal), (1 - diagonal, 1 + diagonal), **kwargs_low)
    kwargs_high = dict(
        transform=ax_high.transAxes,
        color="#202124",
        clip_on=False,
        linewidth=0.8,
    )
    ax_high.plot((-diagonal, +diagonal), (-diagonal, +diagonal), **kwargs_high)
    ax_high.plot((-diagonal, +diagonal), (1 - diagonal, 1 + diagonal), **kwargs_high)

    for y, group in enumerate(groups):
        mean_value = float(ordered.loc[y, "auroc_drop_mean"])
        if group == "DNA_shape_DNAshapeR":
            ax_high.text(
                0.1972,
                y,
                f"{mean_value:.4f}",
                va="center",
                ha="left",
                fontsize=7.2,
                color="#7F1D1D",
            )
        else:
            ax_low.text(
                mean_value + 0.00055,
                y,
                f"{mean_value:.4f}",
                va="center",
                ha="left",
                fontsize=7.0,
                color="#374151",
            )

    fig.supxlabel("Feature importance (AUROC loss)", x=0.62, y=0.045, fontsize=9)
    fig.text(0.025, 0.945, "B", fontsize=12, fontweight="bold", va="top")
    fig.text(
        0.075,
        0.945,
        "E. coli pause-site feature groups",
        fontsize=10,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.96,
        0.94,
        (
            f"RF baseline AUROC = {meta['baseline_auroc']:.4f}\n"
            f"Test n = {meta['n_test']:,}; 10 permutations"
        ),
        fontsize=7.5,
        ha="right",
        va="top",
        color="#4B5563",
    )
    return fig


def save_outputs(
    fig: plt.Figure,
    outdir: Path,
    ordered_summary: pd.DataFrame,
    ordered_repeats: pd.DataFrame,
    meta: dict,
) -> None:
    outdir.mkdir(parents=True, exist_ok=False)
    stem = outdir / "rf_group_permutation_figure6b_like"

    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    ordered_summary.to_csv(outdir / "figure_source_group_summary.tsv", sep="\t", index=False)
    ordered_repeats.to_csv(outdir / "figure_source_group_repeats.tsv", sep="\t", index=False)
    (outdir / "figure_metadata.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (outdir / "figure_legend.txt").write_text(
        (
            "Figure B | Group-level permutation importance for the strict500 "
            "full-feature Random Forest model. Each feature group was jointly "
            "permuted 10 times in the fixed test set (n=10,465; permutation "
            "seed=42). Importance is the decrease in AUROC relative to the "
            "unpermuted RF baseline (AUROC=0.8685). Boxes show the interquartile "
            "range, whiskers show 1.5x IQR, dots are individual permutation "
            "repeats, and diamonds show means. The split x-axis preserves the "
            "large DNA-shape effect while resolving smaller feature-group "
            "effects. Permutation repeats quantify shuffle variability on one "
            "fixed test set and are not biological replicates.\n"
        ),
        encoding="utf-8",
    )

    png_path = stem.with_suffix(".png")
    with Image.open(png_path) as image:
        grayscale = image.convert("L")
        stats = ImageStat.Stat(grayscale)
        extrema = grayscale.getextrema()
        qa = {
            "png_width_px": image.width,
            "png_height_px": image.height,
            "png_mean_grayscale": float(stats.mean[0]),
            "png_grayscale_min": int(extrema[0]),
            "png_grayscale_max": int(extrema[1]),
            "nonblank_pixel_check": bool(extrema[0] < 245 and extrema[1] > 250),
            "exports_present": {
                suffix: stem.with_suffix(suffix).exists()
                for suffix in [".png", ".tiff", ".pdf", ".svg"]
            },
        }
    (outdir / "automated_qa.json").write_text(
        json.dumps(qa, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if not qa["nonblank_pixel_check"] or not all(qa["exports_present"].values()):
        raise RuntimeError(f"Automated figure QA failed: {qa}")


def main() -> None:
    args = parse_args()
    summary = pd.read_csv(args.summary, sep="\t")
    repeats = pd.read_csv(args.repeats, sep="\t")
    meta = validate_inputs(summary, repeats)

    ordered_summary = summary.sort_values("auroc_drop_mean", ascending=False).copy()
    ordered_summary.insert(0, "rank", np.arange(1, len(ordered_summary) + 1))
    ordered_summary.insert(
        2,
        "display_name",
        ordered_summary["feature_group"].map(FRIENDLY_NAMES),
    )
    rank_map = ordered_summary.set_index("feature_group")["rank"].to_dict()
    name_map = ordered_summary.set_index("feature_group")["display_name"].to_dict()
    ordered_repeats = repeats.copy()
    ordered_repeats.insert(
        0, "rank", ordered_repeats["feature_group"].map(rank_map)
    )
    ordered_repeats.insert(
        2, "display_name", ordered_repeats["feature_group"].map(name_map)
    )
    ordered_repeats = ordered_repeats.sort_values(["rank", "repeat"])

    configure_style()
    fig = create_figure(summary, repeats, meta)
    save_outputs(fig, args.outdir, ordered_summary, ordered_repeats, meta)
    print(json.dumps({"status": "ok", "outdir": str(args.outdir), **meta}, sort_keys=True))


if __name__ == "__main__":
    main()
