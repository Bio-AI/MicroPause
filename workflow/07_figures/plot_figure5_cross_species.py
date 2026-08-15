#!/usr/bin/env python3
"""Render the final standalone Figure 5 cross-species panels.

The script only reads frozen model metrics and source-data tables.  It does
not train a model or recompute AUROC, bootstrap intervals, or statistical
tests.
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


ECOLI_BLUE = "#4C78A8"
ECOLI_BLUE_LIGHT = "#A8C0D8"
BSUBTILIS_RED = "#C44E52"
GREY = "#767676"
LIGHT_GREY = "#B6B6B6"
MODELS = ("RF", "LR", "CNN")
VARIANTS = (
    "full", "shape_only", "positional_only", "kmer3_only", "kmer4_only",
    "kmer5_only", "gc_composition_only", "stacking_energy_only",
    "rna_dna_hybrid_only", "rna_hairpin_mfe_only", "g4_only", "no_shape",
)
FEATURE_LABELS = {
    "full": "Full", "shape_only": "DNA shape", "positional_only": "Positional nt",
    "kmer3_only": "3-mer", "kmer4_only": "4-mer", "kmer5_only": "5-mer",
    "gc_composition_only": "GC", "stacking_energy_only": "Stacking",
    "rna_dna_hybrid_only": "RNA-DNA hybrid", "rna_hairpin_mfe_only": "Hairpin/MFE",
    "g4_only": "G4", "no_shape": "No shape",
}
DIRECTIONS = {
    "ecoli_to_bsubtilis": ("ecoli", "bsubtilis", ECOLI_BLUE, r"$\it{E.\ coli}$ $\rightarrow$ $\it{B.\ subtilis}$"),
    "bsubtilis_to_ecoli": ("bsubtilis", "ecoli", BSUBTILIS_RED, r"$\it{B.\ subtilis}$ $\rightarrow$ $\it{E.\ coli}$"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def require_regular(path: Path) -> None:
    if not path.is_file() or path.is_symlink() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Expected a non-empty regular file: {path}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7, "axes.labelsize": 7.2, "xtick.labelsize": 6.4, "ytick.labelsize": 6.4,
        "axes.linewidth": 0.75, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", width=0.75, length=2.8)


def save(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    fig.savefig(output_dir / f"{stem}.png", dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.025)
    fig.savefig(output_dir / f"{stem}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def transfer_source_path(source_root: Path) -> Path:
    final_path = source_root / "f5_1_transfer_source.tsv"
    if final_path.exists():
        require_regular(final_path)
        return final_path
    migration_path = source_root / "f5_1_within_species_vs_transfer_source.tsv"
    require_regular(migration_path)
    return migration_path


def read_transfer(source_root: Path) -> tuple[pd.DataFrame, Path]:
    path = transfer_source_path(source_root)
    data = pd.read_csv(path, sep="\t").rename(columns={
        "target_test_species": "test_species", "ci_low": "ci_lower_2.5pct", "ci_high": "ci_upper_97.5pct",
    })
    required = {"model", "auroc", "test_species", "train_species", "evaluation", "ci_lower_2.5pct", "ci_upper_97.5pct"}
    if not required.issubset(data.columns) or len(data) != 12 or set(data["model"]) != set(MODELS):
        raise ValueError("Unexpected Figure 5 transfer source table")
    return data, path


def read_training_size(source_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    size_path = source_root / "f5_3_training_size_control_source.tsv"
    replicates_path = source_root / "f5_3_training_size_replicates_source.tsv"
    require_regular(size_path)
    require_regular(replicates_path)
    size = pd.read_csv(size_path, sep="\t")
    replicates = pd.read_csv(replicates_path, sep="\t")
    required = {"model", "condition_code", "auroc", "ci_low", "ci_high", "train_n", "n_downsample_subsets"}
    if not required.issubset(size.columns) or len(size) != 9:
        raise ValueError("Unexpected Figure 5 training-size source table")
    return size, replicates, [size_path, replicates_path]


def read_feature_comparisons(project_root: Path) -> tuple[pd.DataFrame, list[Path]]:
    root = project_root / "05_results" / "04_cross_species" / "rf_feature_sets_target_test"
    records: list[dict[str, object]] = []
    inputs: list[Path] = []
    for direction, (source_species, target_species, _, _) in DIRECTIONS.items():
        for order, variant in enumerate(VARIANTS):
            task_root = root / direction / variant
            marker = task_root / "TASK_COMPLETE"
            metric_path = task_root / "metrics.tsv"
            require_regular(marker)
            if marker.read_text(encoding="utf-8").strip() != "PASS":
                raise RuntimeError(f"Feature-set task did not pass: {task_root}")
            require_regular(metric_path)
            metrics = pd.read_csv(metric_path, sep="\t")
            expected = metrics.loc[(metrics["model"] == "RF") & (metrics["split"] == "test")].copy()
            if set(expected["evaluation_role"]) != {"source", "target"} or len(expected) != 2:
                raise ValueError(f"Expected one source and one target RF test metric: {metric_path}")
            for evaluation, label in (("source", "within species (source Test)"), ("target", "cross species (target Test)")):
                row = expected.loc[expected["evaluation_role"] == evaluation].iloc[0]
                records.append({
                    "direction": direction, "source_species": source_species, "target_species": target_species,
                    "variant": variant, "variant_order": order, "feature_set": FEATURE_LABELS[variant],
                    "evaluation": evaluation, "evaluation_label": label, "auroc": float(row["auroc"]),
                    "n_features": int(row["n_features"]), "n_test": int(row["n"]),
                })
            inputs.extend([marker, metric_path])
    return pd.DataFrame.from_records(records), inputs


def plot_transfer_direction(data: pd.DataFrame, target: str, output_dir: Path) -> pd.DataFrame:
    subset = data.loc[data["test_species"].eq(target)].copy()
    source = "ecoli" if target == "bsubtilis" else "bsubtilis"
    color = ECOLI_BLUE if source == "ecoli" else BSUBTILIS_RED
    title = DIRECTIONS[f"{source}_to_{target}"][3]
    fig, ax = plt.subplots(figsize=(3.55, 2.60))
    positions = np.arange(len(MODELS))
    for position, model in enumerate(MODELS):
        pair = subset.loc[subset["model"].eq(model)].set_index("evaluation")
        within, transfer = pair.loc["within_species"], pair.loc["zero_shot_transfer"]
        ax.plot([transfer["auroc"], within["auroc"]], [position, position], color=GREY, linewidth=0.75, zorder=1)
        ax.plot(within["auroc"], position, marker="o", markersize=5.2, markerfacecolor=color, markeredgecolor=color, linestyle="None", zorder=3)
        ax.plot(transfer["auroc"], position, marker="o", markersize=5.2, markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.1, linestyle="None", zorder=4)
    ax.axvline(0.5, color=LIGHT_GREY, linestyle=(0, (2, 2)), linewidth=0.75, zorder=0)
    ax.set_xlim(0.47, 0.92)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_yticks(positions)
    ax.set_yticklabels(MODELS)
    ax.invert_yaxis()
    ax.set_xlabel("Test AUROC")
    fig.suptitle(title, color=color, fontsize=8.0, y=0.98)
    ax.legend(handles=[
        Line2D([0], [0], marker="o", color="none", markerfacecolor=color, markeredgecolor=color, markersize=4.6, label="Within target species"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=color, markersize=4.6, label="Cross-species transfer"),
    ], loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=5.0, handletextpad=0.25, columnspacing=0.90, borderaxespad=0.0)
    clean_axes(ax)
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.19, top=0.72)
    save(fig, output_dir, f"f5_1_{source}_to_{target}")
    return subset


def plot_feature_direction(data: pd.DataFrame, direction: str, output_dir: Path) -> pd.DataFrame:
    source, target, color, title = DIRECTIONS[direction]
    subset = data.loc[data["direction"].eq(direction)].sort_values(["variant_order", "evaluation"], kind="stable")
    within = subset.loc[subset["evaluation"].eq("source")].sort_values("variant_order")
    transfer = subset.loc[subset["evaluation"].eq("target")].sort_values("variant_order")
    x = np.arange(len(VARIANTS))
    fig, ax = plt.subplots(figsize=(5.35, 3.05))
    width = 0.34
    ax.axhline(0.5, color=LIGHT_GREY, linestyle=(0, (2, 2)), linewidth=0.75, zorder=0)
    ax.bar(x - width / 2, within["auroc"], width=width, color=color, edgecolor="none", zorder=2)
    ax.bar(x + width / 2, transfer["auroc"], width=width, facecolor="white", edgecolor=color, linewidth=0.8, hatch="////", zorder=3)
    ax.set_xlim(-0.65, len(VARIANTS) - 0.35)
    ax.set_ylim(0.40, 0.95)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xticks(x)
    ax.set_xticklabels([FEATURE_LABELS[variant] for variant in VARIANTS], rotation=45, ha="right", rotation_mode="anchor", fontsize=5.6)
    ax.set_ylabel("Test AUROC")
    ax.set_title(title, color=color, fontsize=8.0, pad=5)
    ax.legend(handles=[
        Patch(facecolor=color, edgecolor="none", label="within species (source Test)"),
        Patch(facecolor="white", edgecolor=color, hatch="////", label="cross species (target Test)"),
    ], loc="upper right", fontsize=5.3, handlelength=1.4, handletextpad=0.35)
    clean_axes(ax)
    fig.subplots_adjust(left=0.11, right=0.99, bottom=0.36, top=0.86)
    save(fig, output_dir, f"f5_2_{source}_to_{target}")
    return subset


def plot_training_size(data: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    fig, ax = plt.subplots(figsize=(4.35, 2.70))
    definitions = (
        ("ecoli_to_bsubtilis_full", -0.24, ECOLI_BLUE, r"$\it{E.\ coli}$ $\rightarrow$ $\it{B.\ subtilis}$ (n = 49,065)"),
        ("ecoli_to_bsubtilis_matched", 0.0, ECOLI_BLUE_LIGHT, r"$\it{E.\ coli}$ $\rightarrow$ $\it{B.\ subtilis}$ (n = 31,005)"),
        ("bsubtilis_to_ecoli_full", 0.24, BSUBTILIS_RED, r"$\it{B.\ subtilis}$ $\rightarrow$ $\it{E.\ coli}$ (n = 31,005)"),
    )
    x = np.arange(len(MODELS))
    records: list[pd.DataFrame] = []
    for condition, offset, color, label in definitions:
        subset = data.loc[data["condition_code"].eq(condition)].set_index("model").loc[list(MODELS)].reset_index()
        ax.bar(x + offset, subset["auroc"], width=0.20, color=color, edgecolor="none", label=label, zorder=2)
        ax.errorbar(x + offset, subset["auroc"], yerr=[subset["auroc"] - subset["ci_low"], subset["ci_high"] - subset["auroc"]], fmt="none", ecolor="#303030", elinewidth=0.60, capsize=1.6, capthick=0.60, zorder=3)
        records.append(subset)
    ax.axhline(0.5, color=LIGHT_GREY, linestyle=(0, (2, 2)), linewidth=0.75, zorder=0)
    ax.set_ylim(0.47, 0.68)
    ax.set_yticks([0.50, 0.55, 0.60, 0.65])
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS)
    ax.set_ylabel("Target-test AUROC")
    ax.legend(loc="upper left", bbox_to_anchor=(0.00, 1.00), fontsize=5.4, handlelength=1.2, handletextpad=0.35, labelspacing=0.25)
    clean_axes(ax)
    fig.subplots_adjust(left=0.15, right=0.99, bottom=0.19, top=0.76)
    save(fig, output_dir, "f5_3_training_size_control")
    return pd.concat(records, ignore_index=True)


def main() -> None:
    args = parse_args()
    project_root, source_root, output_dir = args.project_root.resolve(), args.source_root.resolve(), args.out
    if not project_root.is_dir() or project_root.is_symlink() or not source_root.is_dir() or source_root.is_symlink():
        raise NotADirectoryError("Project root or Figure 5 source root is invalid")
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Output staging directory must not exist: {output_dir}")
    transfer, transfer_path = read_transfer(source_root)
    training_size, replicates, size_paths = read_training_size(source_root)
    feature_pairs, feature_inputs = read_feature_comparisons(project_root)
    output_dir.mkdir(parents=True)
    style()
    f51a = plot_transfer_direction(transfer, "bsubtilis", output_dir)
    f51b = plot_transfer_direction(transfer, "ecoli", output_dir)
    f52a = plot_feature_direction(feature_pairs, "ecoli_to_bsubtilis", output_dir)
    f52b = plot_feature_direction(feature_pairs, "bsubtilis_to_ecoli", output_dir)
    f53 = plot_training_size(training_size, output_dir)
    f51 = pd.concat([f51a, f51b], ignore_index=True)
    f52 = pd.concat([f52a, f52b], ignore_index=True)
    f51.to_csv(output_dir / "f5_1_transfer_source.tsv", sep="\t", index=False)
    f52.to_csv(output_dir / "f5_2_feature_set_comparison_source.tsv", sep="\t", index=False)
    f53.to_csv(output_dir / "f5_3_training_size_control_source.tsv", sep="\t", index=False)
    replicates.to_csv(output_dir / "f5_3_training_size_replicates_source.tsv", sep="\t", index=False)
    inputs = [transfer_path, *size_paths, *feature_inputs]
    pd.DataFrame({"input_path": [str(path) for path in inputs], "sha256": [sha256(path) for path in inputs]}).to_csv(output_dir / "figure5_main_input_manifest.tsv", sep="\t", index=False)
    pd.DataFrame([
        ("F5-1", "f5_1_ecoli_to_bsubtilis", "Within target species versus cross-species transfer: E. coli to B. subtilis", "f5_1_transfer_source.tsv"),
        ("F5-1", "f5_1_bsubtilis_to_ecoli", "Within target species versus cross-species transfer: B. subtilis to E. coli", "f5_1_transfer_source.tsv"),
        ("F5-2", "f5_2_ecoli_to_bsubtilis", "Feature-set performance in the E. coli source and B. subtilis target Test sets", "f5_2_feature_set_comparison_source.tsv"),
        ("F5-2", "f5_2_bsubtilis_to_ecoli", "Feature-set performance in the B. subtilis source and E. coli target Test sets", "f5_2_feature_set_comparison_source.tsv"),
        ("F5-3", "f5_3_training_size_control", "Training-size control for directional transfer asymmetry", "f5_3_training_size_control_source.tsv"),
    ], columns=["panel", "asset", "question", "source_table"]).to_csv(output_dir / "figure5_main_asset_manifest.tsv", sep="\t", index=False)
    (output_dir / "plot_metadata.json").write_text(json.dumps({
        "figure": "Figure 5: cross-species transfer", "style": "restrained NAR-inspired standalone panels",
        "panels": ["F5-1a", "F5-1b", "F5-2a", "F5-2b", "F5-3"],
        "F5-1": "Filled points are the target species within-species Test AUROC; open points are the cross-species transfer AUROC on that same target Test set. Both are shown as point estimates because only the transfer calculation currently has stored block-bootstrap intervals.",
        "F5-2": "Each feature set contains its source-species Test AUROC and the frozen zero-shot target-Test AUROC. The plot is intentionally point-estimate-only; its role is direct within-versus-transfer comparison across all 12 RF feature sets.",
        "F5-3": "The matched E. coli condition averages three independent downsampled subsets; whiskers are 1,000 target-genomic 50-kb block-bootstrap 95% CIs.",
    }, indent=2) + "\n", encoding="utf-8")
    (output_dir / "PLOT_COMPLETE").write_text("PASS\n", encoding="utf-8")


if __name__ == "__main__":
    main()
