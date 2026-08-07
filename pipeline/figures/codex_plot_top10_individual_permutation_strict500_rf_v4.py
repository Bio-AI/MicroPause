#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from PIL import Image, ImageStat


GROUP_COLORS = {
    "DNA_shape_DNAshapeR": "#C75B64",
    "positional_nucleotide": "#3A7899",
}


def format_position(value: str) -> str:
    position = int(value)
    return "0" if position == 0 else f"{position:+d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot Test Top 10 individual RF permutation importance."
    )
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--repeats", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    return parser.parse_args()


def display_name(feature_name: str) -> str:
    shape_match = re.fullmatch(r"dnashape_([A-Za-z0-9]+)_rel_(-?\d+)", feature_name)
    if shape_match:
        shape, position = shape_match.groups()
        names = {
            "Roll": "Roll",
            "MGW": "Minor groove width",
            "ProT": "Propeller twist",
            "HelT": "Helical twist",
            "EP": "Electrostatic potential",
        }
        return f"{names.get(shape, shape)} at {format_position(position)}"

    nucleotide_match = re.fullmatch(r"pos_rel_(-?\d+)_([ACGT])", feature_name)
    if nucleotide_match:
        position, nucleotide = nucleotide_match.groups()
        return f"{nucleotide} at position {format_position(position)}"

    return feature_name


def validate_inputs(summary: pd.DataFrame, repeats: pd.DataFrame) -> dict:
    required_summary = {
        "test_rank",
        "feature_index",
        "feature_name",
        "feature_group",
        "n_repeats",
        "baseline_auroc",
        "baseline_auprc",
        "auroc_drop_mean",
        "auroc_drop_sd",
        "validation_rank",
    }
    required_repeats = {
        "feature_index",
        "feature_name",
        "feature_group",
        "repeat",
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
    if len(summary) != 10:
        raise ValueError(f"Expected 10 summary rows, found {len(summary)}.")
    if sorted(summary["test_rank"].astype(int)) != list(range(1, 11)):
        raise ValueError("Test ranks are not exactly 1..10.")
    if summary["feature_index"].duplicated().any():
        raise ValueError("Duplicate features in Top 10 summary.")
    if summary.isna().any().any() or repeats.isna().any().any():
        raise ValueError("Missing values detected.")
    if not set(summary["feature_group"]).issubset(GROUP_COLORS):
        raise ValueError("Unexpected feature group in Top 10.")

    top_indices = set(summary["feature_index"].astype(int))
    top_repeats = repeats.loc[repeats["feature_index"].astype(int).isin(top_indices)].copy()
    if set(top_repeats["feature_index"].astype(int)) != top_indices:
        raise ValueError("Repeat table does not cover every Top 10 feature.")
    if top_repeats.duplicated(["feature_index", "repeat"]).any():
        raise ValueError("Duplicate feature/repeat rows.")
    repeat_counts = top_repeats.groupby("feature_index")["repeat"].nunique()
    if not repeat_counts.eq(10).all():
        raise ValueError("Every Top 10 feature must have exactly 10 repeats.")
    if len(top_repeats) != 100:
        raise ValueError(f"Expected 100 Top 10 repeat rows, found {len(top_repeats)}.")

    baseline_auroc = top_repeats["baseline_auroc"].unique()
    baseline_auprc = top_repeats["baseline_auprc"].unique()
    n_test = top_repeats["n_test"].unique()
    if len(baseline_auroc) != 1 or len(baseline_auprc) != 1 or len(n_test) != 1:
        raise ValueError("Baseline metrics or test-set size are not constant.")

    observed_means = top_repeats.groupby("feature_index")["auroc_drop"].mean()
    expected_means = summary.set_index("feature_index")["auroc_drop_mean"]
    expected_means.index = expected_means.index.astype(int)
    if not np.allclose(
        observed_means.sort_index(),
        expected_means.sort_index(),
        atol=1e-12,
    ):
        raise ValueError("Summary AUROC-loss means do not match repeat-level values.")

    validation_top10_overlap = int((summary["validation_rank"].astype(int) <= 10).sum())
    return {
        "baseline_auroc": float(baseline_auroc[0]),
        "baseline_auprc": float(baseline_auprc[0]),
        "n_test": int(n_test[0]),
        "n_features": 10,
        "repeats_per_feature": 10,
        "validation_top10_overlap": validation_top10_overlap,
    }


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "legend.frameon": False,
        }
    )


def create_figure(
    summary: pd.DataFrame,
    repeats: pd.DataFrame,
    meta: dict,
) -> plt.Figure:
    ordered = summary.sort_values("test_rank").reset_index(drop=True)
    top_indices = ordered["feature_index"].astype(int).tolist()
    top_repeats = repeats.loc[
        repeats["feature_index"].astype(int).isin(top_indices)
    ].copy()
    values = [
        top_repeats.loc[
            top_repeats["feature_index"].astype(int) == feature_index
        ].sort_values("repeat")["auroc_drop"].to_numpy(dtype=float)
        for feature_index in top_indices
    ]
    colors = [GROUP_COLORS[group] for group in ordered["feature_group"]]
    labels = [display_name(name) for name in ordered["feature_name"]]
    positions = np.arange(len(ordered))

    all_values = np.concatenate(values)
    right_limit = max(
        float(all_values.max()) * 1.18,
        float(ordered["auroc_drop_mean"].max()) * 1.30,
    )
    left_limit = min(-0.00008, float(all_values.min()) * 1.10)
    annotation_x = right_limit - (right_limit - left_limit) * 0.012

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    fig.subplots_adjust(left=0.30, right=0.96, bottom=0.15, top=0.82)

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
    for y, feature_values, color, mean_value in zip(
        positions,
        values,
        colors,
        ordered["auroc_drop_mean"].astype(float),
    ):
        ax.scatter(
            feature_values,
            y + offsets,
            s=11,
            color=color,
            edgecolor="white",
            linewidth=0.25,
            zorder=3,
            alpha=0.95,
        )
        ax.scatter(
            mean_value,
            y,
            marker="D",
            s=18,
            color="#202124",
            edgecolor="white",
            linewidth=0.35,
            zorder=4,
        )
        ax.text(
            annotation_x,
            y,
            f"{mean_value:.5f}",
            va="center",
            ha="right",
            fontsize=7.1,
            color="#374151",
        )

    ax.set_xlim(left_limit, right_limit)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.axvline(0, color="#7A7A7A", linewidth=0.8, linestyle=(0, (2, 2)))
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Individual-feature importance (AUROC loss)", labelpad=8)
    ax.text(
        annotation_x,
        -0.64,
        "Mean",
        va="bottom",
        ha="right",
        fontsize=7.0,
        color="#5F6368",
    )

    legend_handles = [
        Patch(facecolor=GROUP_COLORS["DNA_shape_DNAshapeR"], alpha=0.72, label="DNA shape"),
        Patch(
            facecolor=GROUP_COLORS["positional_nucleotide"],
            alpha=0.72,
            label="Positional nucleotide",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.015),
        ncol=2,
        fontsize=7.2,
        handlelength=1.2,
        columnspacing=1.2,
    )

    fig.text(
        0.03,
        0.945,
        "E. coli pause-site Top 10 individual features",
        fontsize=11,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.96,
        0.94,
        (
            f"RF baseline AUROC = {meta['baseline_auroc']:.4f}\n"
            f"Test n = {meta['n_test']:,}; 10 permutations\n"
            "Candidates selected on Validation"
        ),
        fontsize=7.5,
        ha="right",
        va="top",
        color="#4B5563",
    )
    return fig


def save_outputs(
    fig: plt.Figure,
    summary: pd.DataFrame,
    repeats: pd.DataFrame,
    meta: dict,
    outdir: Path,
) -> None:
    outdir.mkdir(parents=True, exist_ok=False)
    stem = outdir / "rf_top10_individual_permutation_importance"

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

    ordered = summary.sort_values("test_rank").copy()
    ordered.insert(
        ordered.columns.get_loc("feature_name") + 1,
        "display_name",
        ordered["feature_name"].map(display_name),
    )
    top_indices = set(ordered["feature_index"].astype(int))
    source_repeats = repeats.loc[
        repeats["feature_index"].astype(int).isin(top_indices)
    ].copy()
    display_lookup = ordered.set_index("feature_index")["display_name"].to_dict()
    source_repeats.insert(
        source_repeats.columns.get_loc("feature_name") + 1,
        "display_name",
        source_repeats["feature_index"].astype(int).map(display_lookup),
    )
    source_repeats = source_repeats.sort_values(["validation_rank", "feature_index", "repeat"])

    ordered.to_csv(outdir / "figure_source_top10_summary.tsv", sep="\t", index=False)
    source_repeats.to_csv(
        outdir / "figure_source_top10_repeats.tsv",
        sep="\t",
        index=False,
    )
    (outdir / "figure_metadata.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (outdir / "figure_legend.txt").write_text(
        (
            "Top 10 individual-feature permutation importance for the fixed "
            "strict500 Random Forest model. All 1,827 features were first "
            "screened on the Validation set using three permutations per "
            "feature; the Validation Top 20 were then evaluated on the fixed "
            "Test set using 10 permutations per feature. Features shown here "
            "are ranked by mean Test AUROC loss relative to the unpermuted RF "
            "baseline (AUROC=0.8685; Test n=10,465). Boxes show the interquartile "
            "range, whiskers show 1.5x IQR, dots represent individual permutation "
            "repeats, and diamonds show means. Relative positions are defined "
            "with respect to the shared pause summit. Permutation repeats "
            "quantify shuffle variability on one fixed Test set and are not "
            "biological replicates. Individual-feature losses should not be "
            "summed because correlated features can substitute for one another.\n"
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
        json.dumps(qa, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if not qa["nonblank_pixel_check"] or not all(qa["exports_present"].values()):
        raise RuntimeError(f"Automated QA failed: {qa}")


def main() -> None:
    args = parse_args()
    summary = pd.read_csv(args.summary, sep="\t")
    repeats = pd.read_csv(args.repeats, sep="\t")
    meta = validate_inputs(summary, repeats)
    configure_style()
    fig = create_figure(summary, repeats, meta)
    save_outputs(fig, summary, repeats, meta, args.outdir)
    print(json.dumps({"status": "ok", "outdir": str(args.outdir), **meta}, sort_keys=True))


if __name__ == "__main__":
    main()
