#!/usr/bin/env python3
"""Create a compact RF feature-group transfer forest plot (PNG only)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path(
    "/data/szhao_data/03_Bacterial/species/bsubtilis/results/"
    "cross_species_feature_transfer/full_10groups_plus_controls_rf_lr_v3"
)
SUMMARY = ROOT / "summary_block_bootstrap_v1"
FIGURE_ROOT = ROOT / "figures"
FINAL_OUTDIR = FIGURE_ROOT / "forest_compact_rf_v4"

PRIMARY_META = (
    ("full", "Full", 1827),
    ("shape_only", "DNA shape", 225),
    ("positional_only", "Positional nt", 160),
    ("kmer3_only", "3-mer", 64),
    ("kmer4_only", "4-mer", 256),
    ("kmer5_only", "5-mer", 1024),
    ("gc_composition_only", "GC / composition", 15),
    ("stacking_energy_only", "Stacking energy", 21),
    ("rna_dna_hybrid_only", "RNA–DNA hybrid", 24),
    ("rna_hairpin_mfe_only", "Hairpin / MFE", 6),
    ("g4_only", "G4", 32),
)
CONTROL_META = (
    ("kmer345_only", "3–5-mer combined", 1344),
    ("no_shape", "No DNA shape", 1602),
)
ALL_META = PRIMARY_META + CONTROL_META
DIRECTIONS = (
    ("ecoli_to_bsubtilis", "E. coli → B. subtilis", "#00866F", -0.15),
    ("bsubtilis_to_ecoli", "B. subtilis → E. coli", "#D9655B", 0.15),
)


def atomic_json(payload: dict, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def load_source() -> pd.DataFrame:
    if not (SUMMARY / "RESULT_COMPLETE").is_file():
        raise FileNotFoundError(SUMMARY / "RESULT_COMPLETE")
    points = pd.read_csv(SUMMARY / "target_test_metrics.tsv", sep="\t")
    ci = pd.read_csv(SUMMARY / "block_bootstrap_ci.tsv", sep="\t")
    points = points.loc[points["model"] == "RF"].copy()
    ci = ci.loc[(ci["model"] == "RF") & ci["metric"].isin(["auroc", "auprc"])].copy()
    wide = ci.pivot(
        index=["direction", "model", "variant"],
        columns="metric",
        values=["ci_lower_2.5pct", "ci_upper_97.5pct"],
    )
    wide.columns = [f"{metric}_{stat}" for stat, metric in wide.columns]
    source = points.merge(wide.reset_index(), on=["direction", "model", "variant"], validate="one_to_one")
    expected_variants = {variant for variant, _, _ in ALL_META}
    if len(source) != 2 * len(ALL_META):
        raise RuntimeError(f"Expected {2 * len(ALL_META)} RF rows, found {len(source)}")
    if set(source["variant"]) != expected_variants:
        raise RuntimeError("Variant set differs from the frozen contract")
    if set(source["direction"]) != {item[0] for item in DIRECTIONS}:
        raise RuntimeError("Direction set differs from the frozen contract")
    if source.filter(regex="^(auroc|auprc|prevalence)").isna().any().any():
        raise RuntimeError("Missing point estimate")
    return source


def draw(source: pd.DataFrame, output_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 10.5,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 7.2), sharey=True)
    fig.subplots_adjust(left=0.235, right=0.975, bottom=0.12, top=0.79, wspace=0.19)

    primary_y = np.arange(len(PRIMARY_META), dtype=float)
    control_y = np.array([12.0, 13.0])
    variant_y = {
        **{variant: y for y, (variant, _, _) in zip(primary_y, PRIMARY_META)},
        **{variant: y for y, (variant, _, _) in zip(control_y, CONTROL_META)},
    }
    ytick_positions = list(primary_y) + [11.15] + list(control_y)
    ytick_labels = [
        f"{label}  ({count:,})" for _, label, count in PRIMARY_META
    ] + ["Derived controls"] + [
        f"{label}  ({count:,})" for _, label, count in CONTROL_META
    ]

    for ax, metric, panel_title in zip(axes, ("auroc", "auprc"), ("AUROC", "AUPRC")):
        for row_index, (variant, _, _) in enumerate(ALL_META):
            y_value = variant_y[variant]
            if variant == "full":
                band_color = "#E6F0F5"
            elif variant in {item[0] for item in CONTROL_META}:
                band_color = "#ECEFED"
            else:
                band_color = "#F6F8F7" if row_index % 2 else "white"
            ax.axhspan(y_value - 0.43, y_value + 0.43, color=band_color, zorder=0)
        ax.axhline(11.55, color="#AAB3AF", linewidth=0.9, zorder=1)

        all_lower: list[float] = []
        all_upper: list[float] = []
        plotted = []
        for direction, _, color, offset in DIRECTIONS:
            current = source.loc[source["direction"] == direction].set_index("variant")
            variants = [variant for variant, _, _ in ALL_META]
            x = np.array([float(current.loc[variant, metric]) for variant in variants])
            lo = np.array(
                [float(current.loc[variant, f"{metric}_ci_lower_2.5pct"]) for variant in variants]
            )
            hi = np.array(
                [float(current.loc[variant, f"{metric}_ci_upper_97.5pct"]) for variant in variants]
            )
            yy = np.array([variant_y[variant] for variant in variants]) + offset
            ax.errorbar(
                x,
                yy,
                xerr=np.vstack([x - lo, hi - x]),
                fmt="o",
                color=color,
                ecolor=color,
                markersize=5.7,
                elinewidth=1.35,
                capsize=2.3,
                markeredgecolor="white",
                markeredgewidth=0.55,
                zorder=3,
            )
            plotted.append((x, hi, yy, color))
            all_lower.extend(lo.tolist())
            all_upper.extend(hi.tolist())

        if metric == "auroc":
            baselines = [0.5]
            ax.axvline(0.5, color="#747E7B", linestyle=(0, (3, 2)), linewidth=0.9, zorder=1)
        else:
            baselines = []
            for direction, _, color, _ in DIRECTIONS:
                prevalence = float(source.loc[source["direction"] == direction, "prevalence"].iloc[0])
                baselines.append(prevalence)
                ax.axvline(prevalence, color=color, linestyle=(0, (3, 2)), linewidth=0.8, alpha=0.65, zorder=1)

        raw_min = min(all_lower + baselines)
        raw_max = max(all_upper + baselines)
        span = raw_max - raw_min
        left = max(0.0, raw_min - max(0.012, span * 0.08))
        right = min(1.0, raw_max + max(0.045, span * 0.22))
        ax.set_xlim(left, right)
        label_pad = (right - left) * 0.008
        for x, hi, yy, color in plotted:
            for point, upper, y_value in zip(x, hi, yy):
                ax.text(
                    upper + label_pad,
                    y_value,
                    f"{point:.3f}",
                    ha="left",
                    va="center",
                    fontsize=7.8,
                    color=color,
                    fontweight="bold",
                    clip_on=True,
                )

        ax.set_title(panel_title, loc="left", fontsize=16, fontweight="bold", pad=10)
        ax.set_xlabel(f"Target-Test {panel_title}", fontsize=11.5, fontweight="bold", labelpad=8)
        ax.grid(axis="x", color="#D8DEDB", linewidth=0.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=10)
        ax.tick_params(axis="x", length=3.5)
        ax.set_ylim(-0.65, 13.48)

    axes[0].set_yticks(ytick_positions, ytick_labels)
    axes[0].invert_yaxis()
    for tick in axes[0].get_yticklabels():
        if tick.get_text() == "Derived controls":
            tick.set_color("#65706C")
            tick.set_fontstyle("italic")
            tick.set_fontsize(9.5)
        elif tick.get_text().startswith("Full"):
            tick.set_fontweight("bold")

    legend_handles = [
        Line2D([0], [0], marker="o", color=color, linewidth=1.3, markersize=5.7, label=label)
        for _, label, color, _ in DIRECTIONS
    ]
    fig.suptitle(
        "RF transfer by feature group",
        x=0.235,
        y=0.965,
        ha="left",
        fontsize=20,
        fontweight="bold",
        color="#17201E",
    )
    fig.text(
        0.235,
        0.908,
        "Points: target-Test performance; whiskers: 95% CI from 1,000 target 50-kb block bootstraps.",
        ha="left",
        fontsize=10.3,
        color="#4D5956",
    )
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.975, 0.953),
        ncol=2,
        handletextpad=0.45,
        columnspacing=1.2,
        fontsize=11,
    )
    fig.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    workdir = args.workdir.resolve()
    output_dir = args.output_dir.resolve()

    if output_dir != FINAL_OUTDIR.resolve():
        raise RuntimeError("Unexpected final output directory")
    if workdir.parent != FIGURE_ROOT.resolve() or output_dir.parent != FIGURE_ROOT.resolve():
        raise RuntimeError("Output leaves approved figure root")
    if not workdir.name.startswith(output_dir.name + ".work_"):
        raise RuntimeError("Unexpected work directory name")
    if workdir.exists() or output_dir.exists():
        raise FileExistsError("Refusing to overwrite work/final output")
    workdir.mkdir(parents=True)

    source = load_source()
    png_path = workdir / "feature_group_transfer_rf_forest_compact.png"
    draw(source, png_path)
    atomic_json(
        {
            "status": "complete",
            "figure": "feature_group_transfer_rf_forest_compact_v4",
            "model": "RF",
            "split": "frozen_target_test_block50kb_strict500",
            "bootstrap_replicates": 1000,
            "bootstrap_unit": "target_genomic_block50kb",
            "primary_variants": [item[0] for item in PRIMARY_META],
            "derived_controls": [item[0] for item in CONTROL_META],
            "output": png_path.name,
            "output_format": "PNG only",
            "source_metrics": str(SUMMARY / "target_test_metrics.tsv"),
            "source_ci": str(SUMMARY / "block_bootstrap_ci.tsv"),
        },
        workdir / "figure_manifest.json",
    )
    (workdir / "PLOT_COMPLETE").write_text("complete\n")
    os.replace(workdir, output_dir)
    print(f"PNG\t{output_dir / png_path.name}")
    print(f"PLOT_DONE\t{output_dir}")


if __name__ == "__main__":
    main()
