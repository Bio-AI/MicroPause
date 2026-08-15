#!/usr/bin/env python3
"""Render four standalone Figure 1 panels from frozen, compact source tables."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle


ECOLI_BLUE = "#4C78A8"
BSUB_RED = "#C44E52"
TEXT = "#242424"
GREY = "#7A7A7A"
LIGHT_GREY = "#E8ECEF"
SPLIT_COLOURS = {"train": "#55636F", "val": "#9BA7B0", "test": "#D1D8DD"}


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", width=0.7, length=2.6, color=TEXT)


def save_pair(fig: plt.Figure, output_dir: Path, basename: str) -> None:
    fig.savefig(output_dir / f"{basename}.png", dpi=400, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(output_dir / f"{basename}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def italic_species(species: str) -> str:
    return r"$\it{E.\ coli}$" if species == "ecoli" else r"$\it{B.\ subtilis}$"


def panel_workflow(flow: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.15, 7.1))
    ax.set_axis_off()
    event_counts = flow.pivot(index="species", columns="stage", values="count")
    ecoli = event_counts.loc["ecoli"]
    bsubtilis = event_counts.loc["bsubtilis"]
    stages = [
        ("Sequencing reads", "raw FASTQ; E. coli n = 5; B. subtilis n = 4"),
        ("Trim + align to genome", "Bowtie2; NC_000913.3 / NC_000964.3"),
        ("RNA 3′-end counts", "MAPQ ≥10; RNA-strand corrected"),
        ("paraclu clusters", "minValue 30; maxLen 200 bp; minDensity 2"),
        ("Summit calling", "summit ±10 bp; one-base summit"),
        ("Reproducibility filter", f"support ≥2 samples; {int(ecoli['support_ge2 events']):,} / {int(bsubtilis['support_ge2 events']):,} events"),
        ("Shared summit", "highest multi-sample 3′-end signal per event"),
        ("201-bp matched windows", f"±100 bp; {int(ecoli['valid_201bp positives']):,} / {int(bsubtilis['valid_201bp positives']):,} positives"),
        ("Frozen genomic split", f"block50kb + strict500; {int(ecoli['strict500 rows']):,} / {int(bsubtilis['strict500 rows']):,} windows"),
    ]
    x_center, width, height = 0.50, 0.78, 0.067
    y_positions = np.linspace(0.93, 0.12, len(stages))
    for index, (y, (label, detail)) in enumerate(zip(y_positions, stages)):
        rect = Rectangle(
            (x_center - width / 2, y - height / 2),
            width,
            height,
            facecolor="#F6F8FA",
            edgecolor="#596A75",
            linewidth=0.65,
        )
        ax.add_patch(rect)
        ax.text(x_center, y + 0.010, label, ha="center", va="center", fontsize=6.4, fontweight="bold", color=TEXT)
        ax.text(x_center, y - 0.014, detail, ha="center", va="center", fontsize=5.0, color=TEXT)
        if index < len(stages) - 1:
            arrow = FancyArrowPatch(
                (x_center, y - height / 2 - 0.003),
                (x_center, y_positions[index + 1] + height / 2 + 0.003),
                arrowstyle="-|>",
                mutation_scale=6,
                linewidth=0.55,
                color="#596A75",
            )
            ax.add_patch(arrow)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    save_pair(fig, output_dir, "f1_1_shared_summit_workflow")


def panel_support(support: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(5.7, 2.45), sharey=True)
    for ax, species, colour in zip(axes, ("ecoli", "bsubtilis"), (ECOLI_BLUE, BSUB_RED)):
        data = support.loc[support["species"].eq(species)].sort_values("support_count")
        x = np.arange(len(data))
        ax.bar(x, data["percent_of_retained_events"], width=0.66, color=colour, edgecolor="none")
        for position, percent in zip(x, data["percent_of_retained_events"]):
            ax.text(position, percent + 1.5, f"{percent:.0f}%", ha="center", va="bottom", fontsize=6.2)
        ax.set_xticks(x, data["support_count"].astype(str))
        ax.set_xlabel("formal samples supporting event")
        ax.text(0.02, 0.95, italic_species(species), color=colour, transform=ax.transAxes, ha="left", va="top", fontsize=7.2, fontweight="bold")
        ax.text(0.98, 0.95, f"n = {int(data['retained_event_total'].iloc[0]):,}", transform=ax.transAxes, ha="right", va="top", fontsize=6.1, color=GREY)
        clean_axes(ax)
        ax.set_ylim(0, 62)
    axes[0].set_ylabel("retained consensus events (%)")
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.22, top=0.96, wspace=0.18)
    save_pair(fig, output_dir, "f1_2_reproducibility_support")


def panel_split_design(split_data: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(5.7, 2.3), sharex=True, sharey=True)
    order = ["train", "val", "test"]
    labels = {"train": "Train", "val": "Validation", "test": "Test"}
    for ax, species, colour in zip(axes, ("ecoli", "bsubtilis"), (ECOLI_BLUE, BSUB_RED)):
        data = split_data.loc[split_data["species"].eq(species)].set_index("split").loc[order]
        y = np.arange(len(order))[::-1]
        total = int(data["n_windows"].sum())
        for y_pos, split in zip(y, order):
            count = int(data.loc[split, "n_windows"])
            fraction = count / total
            ax.barh(y_pos, fraction, color=SPLIT_COLOURS[split], height=0.56, edgecolor="none")
            ax.text(fraction + 0.025, y_pos, f"{count:,}; {int(data.loc[split, 'n_blocks'])} blocks", va="center", ha="left", fontsize=5.6, color=TEXT)
        min_distance = int(data["observed_min_cross_split_distance_bp"].iloc[0])
        ax.set_title(italic_species(species), loc="left", color=colour, fontsize=7.0, fontweight="bold", pad=4)
        ax.text(0.00, -0.15, f"minimum cross-split distance: {min_distance} bp", transform=ax.transAxes, ha="left", va="top", fontsize=5.5, color=TEXT)
        ax.set_yticks(y)
        ax.set_xlim(0, 1.35)
        ax.set_xticks([])
        clean_axes(ax)
        ax.spines["bottom"].set_visible(False)
    axes[0].set_yticklabels([labels[item] for item in order])
    axes[1].tick_params(axis="y", left=False, labelleft=False)
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.18, top=0.90, wspace=0.38)
    save_pair(fig, output_dir, "f1_3_frozen_split_design")


def panel_external_validation(gajos: pd.DataFrame, output_dir: Path) -> None:
    fig = plt.figure(figsize=(6.3, 2.45))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.34, 1.96], wspace=0.33)
    mapping_ax = fig.add_subplot(grid[0, 0])
    ax = fig.add_subplot(grid[0, 1])

    mapping_ax.set_axis_off()
    mapping_ax.text(0.20, 0.96, "Gajos et al.", ha="center", va="top", fontsize=6.2, fontweight="bold", color=TEXT)
    mapping_ax.text(0.20, 0.88, "RNAP position", ha="center", va="top", fontsize=5.3, color=TEXT)
    mapping_ax.text(0.80, 0.96, "This study", ha="center", va="top", fontsize=6.2, fontweight="bold", color=TEXT)
    mapping_ax.text(0.80, 0.88, "relative summit", ha="center", va="top", fontsize=5.3, color=TEXT)
    row_positions = np.linspace(0.74, 0.18, len(gajos))
    for y, row in zip(row_positions, gajos.itertuples(index=False)):
        paper_position = f"{row.paper_rnap_position:+d}" if row.paper_rnap_position > 0 else str(row.paper_rnap_position)
        summit_position = f"{row.summit_relative_position:+d}" if row.summit_relative_position > 0 else str(row.summit_relative_position)
        mapping_ax.text(0.20, y, f"{paper_position}  {row.expected_base_group}", ha="center", va="center", fontsize=6.5, color=TEXT)
        mapping_ax.annotate("", xy=(0.67, y), xytext=(0.34, y), arrowprops={"arrowstyle": "->", "lw": 0.65, "color": "#596A75"})
        mapping_ax.text(0.80, y, f"{summit_position}  {row.expected_base_group}", ha="center", va="center", fontsize=6.5, color=TEXT)
    mapping_ax.set_xlim(0, 1)
    mapping_ax.set_ylim(0, 1)

    x = np.arange(len(gajos))
    values = gajos["frequency_difference_percentage_points"].to_numpy(float)
    bars = ax.bar(x, values, width=0.62, color=ECOLI_BLUE, edgecolor="none")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.9, f"+{value:.1f}", ha="center", va="bottom", fontsize=6.2)
    ax.axhline(0, color=GREY, linewidth=0.65)
    ax.set_xticks(x, gajos["position_label"])
    ax.set_ylabel("pause-positive − matched-negative\nbase frequency (percentage points)")
    ax.set_xlabel("published RNAP position and expected base")
    ax.text(0.02, 0.96, r"$\it{E.\ coli}$", transform=ax.transAxes, ha="left", va="top", fontsize=7.0, fontweight="bold", color=ECOLI_BLUE)
    ax.text(0.98, 0.96, "all BH q < 0.001", transform=ax.transAxes, ha="right", va="top", fontsize=5.6, color=TEXT)
    ax.set_ylim(0, max(values) + 8)
    clean_axes(ax)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.25, top=0.95)
    save_pair(fig, output_dir, "f1_4_external_sequence_validation")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_asset_manifest(output_dir: Path) -> None:
    records = []
    for path in sorted(output_dir.glob("f1_*")):
        if path.suffix in {".png", ".pdf"}:
            records.append({"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)})
    if len(records) != 8:
        raise RuntimeError(f"Expected 8 Figure 1 image assets, found {len(records)}")
    pd.DataFrame(records).to_csv(output_dir / "figure1_asset_manifest.tsv", sep="\t", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--panels",
        nargs="+",
        choices=("f1_1", "f1_2", "f1_3", "f1_4"),
        default=("f1_1", "f1_2", "f1_3", "f1_4"),
        help="Panels to render; defaults to all four panels.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Permit replacement of only the requested panel assets.")
    args = parser.parse_args()

    if not args.source_dir.is_dir() or args.output_dir != args.source_dir:
        raise ValueError("Figure 1 source and output directories must be the same prepared work directory")
    required = [
        "f1_1_workflow_source.tsv",
        "f1_2_reproducibility_support_source.tsv",
        "f1_3_frozen_split_source.tsv",
        "f1_4_external_sequence_validation_source.tsv",
        "figure1_input_manifest.tsv",
    ]
    missing = [name for name in required if not (args.source_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Figure 1 source files: {', '.join(missing)}")
    panel_assets = {
        "f1_1": "f1_1_shared_summit_workflow",
        "f1_2": "f1_2_reproducibility_support",
        "f1_3": "f1_3_frozen_split_design",
        "f1_4": "f1_4_external_sequence_validation",
    }
    requested_assets = [panel_assets[panel] for panel in args.panels]
    existing = [
        args.output_dir / f"{asset}.{suffix}"
        for asset in requested_assets
        for suffix in ("png", "pdf")
        if (args.output_dir / f"{asset}.{suffix}").exists()
    ]
    if existing and not args.overwrite:
        raise FileExistsError("Requested Figure 1 assets already exist; use --overwrite after a path-level audit.")

    style()
    if "f1_1" in args.panels:
        panel_workflow(pd.read_csv(args.source_dir / "f1_1_workflow_source.tsv", sep="\t"), args.output_dir)
    if "f1_2" in args.panels:
        panel_support(pd.read_csv(args.source_dir / "f1_2_reproducibility_support_source.tsv", sep="\t"), args.output_dir)
    if "f1_3" in args.panels:
        panel_split_design(pd.read_csv(args.source_dir / "f1_3_frozen_split_source.tsv", sep="\t"), args.output_dir)
    if "f1_4" in args.panels:
        panel_external_validation(pd.read_csv(args.source_dir / "f1_4_external_sequence_validation_source.tsv", sep="\t"), args.output_dir)
    write_asset_manifest(args.output_dir)
    metadata = {
        "figure": "Figure 1",
        "panels": ["F1-1", "F1-2", "F1-3", "F1-4"],
        "style": "NAR-inspired standalone panels; muted E. coli blue, B. subtilis red; no grid; no top/right spines; no internal panel letters.",
        "exports": ["PNG", "PDF"],
    }
    (args.output_dir / "plot_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "PLOT_COMPLETE").write_text("PASS\n", encoding="utf-8")


if __name__ == "__main__":
    main()
