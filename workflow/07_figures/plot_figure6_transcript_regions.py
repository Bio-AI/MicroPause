#!/usr/bin/env python3
"""Render standalone Figure 6 panels from frozen transcript-region statistics.

This script does not assign pause sites, calculate occurrence rates, bootstrap
confidence intervals, or test hypotheses.  It renders the already-final
primary-mask statistics after they have been copied into the Figure 6 source
directory with their provenance recorded.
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
from matplotlib.patches import Rectangle


ECOLI_BLUE = "#4C78A8"
BSUBTILIS_RED = "#C44E52"
TEXT = "#1E1E1E"
MID_GREY = "#777777"
LIGHT_GREY = "#B7B7B7"
SCHEME_BLUE = "#B9D2E6"
SCHEME_BLUE_DARK = "#88B2D0"
SCHEME_GREY = "#D8D8D8"
SCHEME_TAN = "#E8CFAB"

REGIONS = (
    "tss_proximal_0_49",
    "leader_post_tss",
    "first_cds_start_0_49",
    "terminal_cds_stop_0_49",
    "tts_trailer_proximal_0_49",
)
REGION_LABELS = {
    "tss_proximal_0_49": "TSS downstream\n(0–49 nt)",
    "leader_post_tss": "5′ leader",
    "first_cds_start_0_49": "First CDS start\n(0–49 nt)",
    "terminal_cds_stop_0_49": "Terminal CDS stop\n(last 50 nt)",
    "tts_trailer_proximal_0_49": "TTS trailer\n(0–49 nt)",
}
SPECIES = {
    "ecoli": (ECOLI_BLUE, r"$\it{E.\ coli}$"),
    "bsubtilis": (BSUBTILIS_RED, r"$\it{B.\ subtilis}$"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def require_regular(path: Path) -> None:
    if not path.is_file() or path.is_symlink() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Expected non-empty regular input: {path}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.3,
        "ytick.labelsize": 6.1,
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", width=0.75, length=2.8)


def save(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    fig.savefig(output_dir / f"{stem}.png", dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(output_dir / f"{stem}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def q_label(value: float) -> str:
    return "q < 0.001" if value < 0.001 else f"q = {value:.3f}"


def read_sources(source_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    effect_path = source_root / "occurrence_vs_internal_cds.tsv"
    summary_path = source_root / "occurrence_summary.tsv"
    rules_path = source_root / "region_definition_v1.md"
    for path in (effect_path, summary_path, rules_path):
        require_regular(path)
    effects = pd.read_csv(effect_path, sep="\t")
    summary = pd.read_csv(summary_path, sep="\t")
    required_effects = {"species", "region", "reference", "rate_ratio", "rr_ci_low", "rr_ci_high", "bh_q_value_global_10_contrasts"}
    required_summary = {"species", "region", "pause_count_evaluable", "covered_positions_ge1_sample", "occurrence_per_1000_covered"}
    if not required_effects.issubset(effects.columns) or not required_summary.issubset(summary.columns):
        raise ValueError("Figure 6 source tables lack required columns")
    if set(effects["species"]) != set(SPECIES) or set(effects["region"]) != set(REGIONS):
        raise ValueError("Figure 6 effect table is inconsistent with six-region primary mask")
    if set(summary["species"]) != set(SPECIES) or "internal_cds" not in set(summary["region"]):
        raise ValueError("Figure 6 occurrence summary is inconsistent with primary mask")
    return effects, summary, [effect_path, summary_path, rules_path]


def plot_region_scheme(output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.30, 1.75))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.14)
    ax.axis("off")

    y, height = 0.47, 0.22
    segments = (
        (0.07, 0.15, SCHEME_BLUE_DARK),
        (0.15, 0.27, SCHEME_BLUE),
        (0.27, 0.39, SCHEME_BLUE_DARK),
        (0.39, 0.66, SCHEME_GREY),
        (0.66, 0.78, SCHEME_TAN),
        (0.78, 0.90, "#F0E0C8"),
    )
    for left, right, color in segments:
        ax.add_patch(Rectangle((left, y), right - left, height, facecolor=color, edgecolor="#555555", linewidth=0.60))
    ax.text(0.525, y + height / 2, "Internal CDS\n(reference)", ha="center", va="center", fontsize=5.5, color=TEXT, linespacing=1.05)

    annotation_positions = (
        (0.11, 0.88, "TSS downstream\n0–49 nt", "top"),
        (0.21, 0.27, "5′ leader", "bottom"),
        (0.33, 0.88, "First CDS start\n0–49 nt", "top"),
        (0.72, 0.88, "Terminal CDS stop\nlast 50 nt", "top"),
        (0.84, 0.27, "TTS trailer\n0–49 nt", "bottom"),
    )
    for x, label_y, label, side in annotation_positions:
        end_y = y + height if side == "top" else y
        start_y = label_y - 0.06 if side == "top" else label_y + 0.05
        ax.plot([x, x], [start_y, end_y], color="#777777", linewidth=0.50, zorder=1)
        ax.text(x, label_y, label, ha="center", va="center", fontsize=5.25, color=TEXT, linespacing=1.04, zorder=2)

    for x, label in ((0.07, "TSS"), (0.90, "TTS")):
        ax.plot([x, x], [y - 0.06, y + height + 0.06], color="#444444", linewidth=0.75)
        ax.text(x, y - 0.12, label, ha="center", va="top", fontsize=6.2, color=TEXT)
    ax.annotate("transcription", xy=(0.88, 1.07), xytext=(0.16, 1.07), arrowprops={"arrowstyle": "->", "lw": 0.75, "color": "#555555"}, ha="center", va="center", fontsize=6.0, color="#555555")
    save(fig, output_dir, "f6_1_transcript_region_scheme")


def plot_effects(effects: pd.DataFrame, species: str, output_dir: Path) -> pd.DataFrame:
    color, title = SPECIES[species]
    subset = effects.loc[effects["species"].eq(species)].copy()
    subset["_order"] = subset["region"].map({region: i for i, region in enumerate(REGIONS)})
    subset = subset.sort_values("_order", kind="stable").reset_index(drop=True)
    y = np.arange(len(REGIONS))
    fig, ax = plt.subplots(figsize=(4.75, 3.05))
    ax.axvline(1.0, color=LIGHT_GREY, linestyle=(0, (2, 2)), linewidth=0.75, zorder=0)
    for index, row in subset.iterrows():
        significant = float(row["bh_q_value_global_10_contrasts"]) < 0.05
        ax.errorbar(
            float(row["rate_ratio"]), index,
            xerr=[[float(row["rate_ratio"]) - float(row["rr_ci_low"])], [float(row["rr_ci_high"]) - float(row["rate_ratio"])]],
            fmt="o", markersize=4.8, markerfacecolor=color if significant else "white",
            markeredgecolor=color, markeredgewidth=1.05, ecolor=color,
            elinewidth=0.90, capsize=2.0, capthick=0.90, zorder=3,
        )
        ax.text(3.03, index, q_label(float(row["bh_q_value_global_10_contrasts"])), va="center", ha="left", fontsize=5.8, color=TEXT)
    ax.set_xlim(0.65, 3.62)
    ax.set_xticks([0.75, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax.set_yticks(y)
    ax.set_yticklabels([REGION_LABELS[region] for region in subset["region"]])
    ax.invert_yaxis()
    ax.set_xlabel("Pause occurrence rate ratio vs internal CDS")
    ax.set_title(title, color=color, fontsize=8.2, pad=4)
    ax.text(3.03, -0.72, "BH q", ha="left", va="center", fontsize=5.8, fontweight="bold", color=TEXT)
    clean_axes(ax)
    fig.subplots_adjust(left=0.31, right=0.93, bottom=0.19, top=0.86)
    save(fig, output_dir, f"f6_{2 if species == 'ecoli' else 3}_{species}_region_effects")
    return subset.drop(columns="_order")


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    output_dir = args.out
    if not source_root.is_dir() or source_root.is_symlink():
        raise NotADirectoryError(f"Invalid Figure 6 source directory: {source_root}")
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Staging directory already exists: {output_dir}")
    effects, summary, inputs = read_sources(source_root)
    output_dir.mkdir(parents=True)
    style()
    plot_region_scheme(output_dir)
    f62 = plot_effects(effects, "ecoli", output_dir)
    f63 = plot_effects(effects, "bsubtilis", output_dir)
    pd.concat([f62, f63], ignore_index=True).to_csv(output_dir / "f6_region_effects_source.tsv", sep="\t", index=False)
    summary.to_csv(output_dir / "f6_occurrence_summary_source.tsv", sep="\t", index=False)
    pd.DataFrame({"input_path": [str(path) for path in inputs], "sha256": [sha256(path) for path in inputs]}).to_csv(output_dir / "figure6_input_manifest.tsv", sep="\t", index=False)
    pd.DataFrame([
        ("F6-1", "f6_1_transcript_region_scheme", "Six mutually exclusive transcript-aware regions and internal-CDS reference", "region_definition_v1.md"),
        ("F6-2", "f6_2_ecoli_region_effects", "E. coli pause-occurrence rate ratios relative to internal CDS", "f6_region_effects_source.tsv"),
        ("F6-3", "f6_3_bsubtilis_region_effects", "B. subtilis pause-occurrence rate ratios relative to internal CDS", "f6_region_effects_source.tsv"),
    ], columns=["panel", "asset", "question", "source_table"]).to_csv(output_dir / "figure6_asset_manifest.tsv", sep="\t", index=False)
    (output_dir / "plot_metadata.json").write_text(json.dumps({
        "figure": "Figure 6: transcript-aware pausing landscape",
        "claim": "Pause occurrence varies across transcript landmarks, with species-specific regional effects.",
        "statistics": "Occurrence = shared-summit count per 1,000 covered positions. Effects are rate ratios relative to internal CDS. Whiskers are 95% CIs from 1,000 50-kb genomic-block bootstraps. q values use global BH correction across ten species-by-region contrasts.",
        "interpretation": "Filled markers indicate BH q < 0.05; open markers indicate q >= 0.05. The linear rate-ratio scale was selected for direct readability around the internal-CDS reference of 1.",
        "annotation_scope": "Primary mutually exclusive transcript-aware mask: source-tagged RegulonDB GSE117273 candidate transcription units for E. coli and BSGatlas transcript models for B. subtilis, with GFF-completed internal CDS.",
    }, indent=2) + "\n", encoding="utf-8")
    (output_dir / "PLOT_COMPLETE").write_text("PASS\n", encoding="utf-8")


if __name__ == "__main__":
    main()
