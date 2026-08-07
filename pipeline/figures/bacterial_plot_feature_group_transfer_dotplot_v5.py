#!/usr/bin/env python3
"""Create manuscript and PPT versions of one evidence-identical transfer figure."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(
    "/data/szhao_data/03_Bacterial/species/bsubtilis/results/"
    "cross_species_feature_transfer/full_10groups_plus_controls_rf_lr_v3"
)
SUMMARY = ROOT / "summary_block_bootstrap_v1"

VARIANT_META = (
    ("full", "Full", 1827),
    ("shape_only", "DNA shape only", 225),
    ("positional_only", "Positional nucleotide only", 160),
    ("kmer3_only", "3-mer only", 64),
    ("kmer4_only", "4-mer only", 256),
    ("kmer5_only", "5-mer only", 1024),
    ("gc_composition_only", "GC/composition only", 15),
    ("stacking_energy_only", "Stacking energy only", 21),
    ("rna_dna_hybrid_only", "RNA-DNA hybrid only", 24),
    ("rna_hairpin_mfe_only", "RNA hairpin/MFE only", 6),
    ("g4_only", "G4 only", 32),
    ("kmer345_only", "3-5-mer combined", 1344),
    ("no_shape", "No DNA shape", 1602),
)
DIRECTIONS = (
    ("ecoli_to_bsubtilis", "E. coli → B. subtilis", "#00866F", -0.13),
    ("bsubtilis_to_ecoli", "B. subtilis → E. coli", "#D9655B", 0.13),
)


def atomic_tsv(frame: pd.DataFrame, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, sep="\t", index=False)
    os.replace(temp, path)


def atomic_json(payload: dict, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def load_source(model: str) -> pd.DataFrame:
    if not (SUMMARY / "RESULT_COMPLETE").is_file():
        raise FileNotFoundError(f"Missing completion marker: {SUMMARY / 'RESULT_COMPLETE'}")
    points = pd.read_csv(SUMMARY / "target_test_metrics.tsv", sep="\t")
    ci = pd.read_csv(SUMMARY / "block_bootstrap_ci.tsv", sep="\t")
    points = points.loc[points["model"] == model].copy()
    ci = ci.loc[(ci["model"] == model) & ci["metric"].isin(["auroc", "auprc"])].copy()
    wide = ci.pivot(
        index=["direction", "model", "variant"],
        columns="metric",
        values=["ci_lower_2.5pct", "ci_upper_97.5pct"],
    )
    wide.columns = [f"{metric}_{stat}" for stat, metric in wide.columns]
    wide = wide.reset_index()
    source = points.merge(wide, on=["direction", "model", "variant"], validate="one_to_one")
    expected = 2 * len(VARIANT_META)
    if len(source) != expected:
        raise RuntimeError(f"Expected {expected} {model} target-Test rows, found {len(source)}")
    required = {v for v, _, _ in VARIANT_META}
    if set(source["variant"]) != required:
        raise RuntimeError("Variant set differs from the frozen plotting contract")
    if source[["auroc", "auprc", "prevalence"]].isna().any().any():
        raise RuntimeError("Missing point metrics")
    return source


def draw(source: pd.DataFrame, profile: str, output_dir: Path, model: str) -> list[str]:
    ppt = profile == "ppt"
    figsize = (13.0, 7.1) if ppt else (7.2, 6.8)
    base_font = 12.0 if ppt else 7.2
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": base_font,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    fig.subplots_adjust(left=0.25 if ppt else 0.30, right=0.98, bottom=0.22, top=0.82, wspace=0.12)
    y = np.arange(len(VARIANT_META))
    labels = [f"{label}  (n={count:,})" for _, label, count in VARIANT_META]
    lookup = {variant: i for i, (variant, _, _) in enumerate(VARIANT_META)}

    for ax, metric, title in zip(axes, ("auroc", "auprc"), ("AUROC", "AUPRC")):
        values_for_limits = []
        for direction, direction_label, color, offset in DIRECTIONS:
            current = source.loc[source["direction"] == direction].set_index("variant")
            x = np.array([float(current.loc[v, metric]) for v, _, _ in VARIANT_META])
            lo = np.array([float(current.loc[v, f"{metric}_ci_lower_2.5pct"]) for v, _, _ in VARIANT_META])
            hi = np.array([float(current.loc[v, f"{metric}_ci_upper_97.5pct"]) for v, _, _ in VARIANT_META])
            yy = y + offset
            ax.errorbar(
                x,
                yy,
                xerr=np.vstack([x - lo, hi - x]),
                fmt="o",
                color=color,
                ecolor=color,
                markersize=5.0 if ppt else 3.5,
                elinewidth=1.4 if ppt else 0.9,
                capsize=2.2 if ppt else 1.6,
                markeredgecolor="white",
                markeredgewidth=0.45,
                label=direction_label,
                zorder=3,
            )
            values_for_limits.extend(lo.tolist() + hi.tolist())
        if metric == "auroc":
            ax.axvline(0.5, color="#707070", linestyle=(0, (3, 2)), linewidth=0.9, zorder=1)
        else:
            for direction, _, color, _ in DIRECTIONS:
                prevalence = float(source.loc[source["direction"] == direction, "prevalence"].iloc[0])
                ax.axvline(prevalence, color=color, linestyle=(0, (3, 2)), linewidth=0.85, alpha=0.7, zorder=1)
        xmin = min(values_for_limits + [0.5])
        xmax = max(values_for_limits + [0.5])
        pad = max(0.012, (xmax - xmin) * 0.12)
        ax.set_xlim(max(0.0, xmin - pad), min(1.0, xmax + pad))
        ax.set_title(title, loc="left", fontweight="bold", fontsize=base_font + 1.5)
        ax.set_xlabel(f"Target-Test {title} (95% block-bootstrap CI)")
        ax.grid(axis="x", color="#D9DEDC", linewidth=0.55)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=3)
        ax.axhline(10.5, color="#AEB7B3", linewidth=0.8)

    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=2,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1.0,
    )
    fig.suptitle(
        f"Feature-group-specific cross-species transfer ({model})",
        x=0.25 if ppt else 0.30,
        y=0.985,
        ha="left",
        fontsize=base_font + 3.0,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.025,
        "Points: frozen zero-shot target-Test performance; whiskers: 95% CI from 1,000 target 50-kb genomic-block bootstrap resamples.\n"
        "Dashed lines: AUROC = 0.5; AUPRC = direction-specific target prevalence. n = number of input features.",
        ha="center",
        va="bottom",
        fontsize=base_font - 1.2,
        color="#48524F",
    )
    stem = output_dir / f"feature_group_transfer_{model.lower()}_{profile}"
    outputs = []
    formats = (("png", 300), ("svg", 300), ("pdf", 300), ("tiff", 600))
    for suffix, dpi in formats:
        path = stem.with_suffix(f".{suffix}")
        fig.savefig(path, dpi=dpi, facecolor="white")
        outputs.append(str(path))
    plt.close(fig)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    workdir = args.workdir.resolve()
    expected_parent = (ROOT / "figures").resolve()
    if output_dir.parent != expected_parent or output_dir.name != "dotplot_auroc_auprc_v3":
        raise RuntimeError("Plot output leaves the approved versioned result directory")
    if workdir.parent != expected_parent or not workdir.name.startswith(output_dir.name + ".work_"):
        raise RuntimeError("Unexpected plot work directory")
    if output_dir.exists() or workdir.exists():
        raise FileExistsError("Refusing to overwrite plot work/final output")
    workdir.mkdir(parents=True)

    source_frames = []
    outputs = []
    for model in ("RF", "LR"):
        source = load_source(model)
        source_frames.append(source)
        for profile in ("manuscript", "ppt"):
            outputs.extend(draw(source, profile, workdir, model))
    source_all = pd.concat(source_frames, ignore_index=True)
    source_all["variant_order"] = source_all["variant"].map(
        {variant: i + 1 for i, (variant, _, _) in enumerate(VARIANT_META)}
    )
    source_all["feature_count"] = source_all["variant"].map(
        {variant: count for variant, _, count in VARIANT_META}
    )
    atomic_tsv(source_all.sort_values(["model", "direction", "variant_order"]), workdir / "source_data_plot.tsv")
    atomic_json(
        {
            "status": "complete",
            "analysis_root": str(ROOT),
            "summary_dir": str(SUMMARY),
            "models": ["RF", "LR"],
            "profiles": ["manuscript", "ppt"],
            "variant_order": [v for v, _, _ in VARIANT_META],
            "directions": [d for d, _, _, _ in DIRECTIONS],
            "outputs": [Path(path).name for path in outputs],
            "note": "PPT and manuscript exports use identical evidence, ordering, colors, CIs, and baselines; only dimensions and typography differ.",
        },
        workdir / "figure_manifest.json",
    )
    (workdir / "PLOT_COMPLETE").write_text("complete\n")
    os.replace(workdir, output_dir)
    print(f"Wrote {len(outputs)} figure files to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
