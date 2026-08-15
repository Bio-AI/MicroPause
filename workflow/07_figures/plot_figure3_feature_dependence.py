#!/usr/bin/env python3
"""Render the stand-alone Figure 3 feature-dependence panels.

The script does not train or refit any model.  It reads the frozen formal RF
interpretation tables for both species, validates their internal agreement,
and creates five independent publication panels plus source-data manifests.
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
    "ecoli": {"label": r"$E.\ coli$", "color": "#4C78A8"},
    "bsubtilis": {"label": r"$B.\ subtilis$", "color": "#C44E52"},
}
GROUP_ORDER = [
    "DNA_shape_DNAshapeR",
    "positional_nucleotide",
    "RNA_DNA_hybrid_approx",
    "stacking_energy",
    "RNA_hairpin_MFE",
    "G4_features_python",
    "kmer5",
    "kmer4",
    "kmer3",
    "GC_composition",
]
GROUP_LABELS = {
    "DNA_shape_DNAshapeR": "DNA shape",
    "positional_nucleotide": "Positional nucleotide",
    "RNA_DNA_hybrid_approx": "RNA-DNA hybrid",
    "stacking_energy": "Stacking energy",
    "RNA_hairpin_MFE": "RNA hairpin/MFE",
    "G4_features_python": "G4 features",
    "kmer5": "5-mer",
    "kmer4": "4-mer",
    "kmer3": "3-mer",
    "GC_composition": "GC/composition",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    return parser.parse_args()


def require_regular_file(path: Path) -> None:
    if not path.is_file() or path.is_symlink() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Expected a non-empty regular file: {path}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7.5,
            "axes.titlesize": 8,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def input_paths(project_root: Path) -> dict[str, dict[str, Path]]:
    model_root = project_root / "05_results" / "02_models"
    supplementary_root = project_root / "05_results" / "05_supplementary"
    paths: dict[str, dict[str, Path]] = {}
    for species in SPECIES:
        permutation_dir = (
            model_root / species / "rf" / "permutation_importance_group_seed42"
            if species == "ecoli"
            else model_root / species / "rf" / "permutation_importance_group_seed42_v1"
        )
        ablation_dir = model_root / species / "rf" / "group_leave_one_out_ablation_seed42_v1"
        single_dir = model_root / species / "rf" / "individual_permutation_valscreen_testconfirm_v1"
        redundancy_dir = supplementary_root / species / "validity_controls" / "shape_kmer_information_overlap"
        paths[species] = {
            "group_permutation": permutation_dir / "group_permutation_importance_summary.tsv",
            "group_permutation_metadata": permutation_dir / "run_metadata.json",
            "group_ablation": ablation_dir / "rf_group_leave_one_out_test_summary.tsv",
            "single_feature": single_dir / "test_top10_individual_features.tsv",
            "single_feature_repeats": single_dir / "test_top20_individual_permutation_repeats.tsv",
            "shape_kmer": redundancy_dir / "shape_importance_vs_kmer_redundancy_crossref.tsv",
            "shape_kmer_metadata": redundancy_dir / "run_metadata.json",
        }
    return paths


def read_inputs(project_root: Path) -> tuple[dict[str, dict[str, pd.DataFrame]], pd.DataFrame]:
    tables: dict[str, dict[str, pd.DataFrame]] = {}
    manifest_rows: list[dict[str, str]] = []
    for species, roles in input_paths(project_root).items():
        tables[species] = {}
        for role, path in roles.items():
            require_regular_file(path)
            manifest_rows.append(
                {"species": species, "role": role, "path": str(path), "sha256": sha256(path)}
            )
            if path.suffix == ".tsv":
                tables[species][role] = pd.read_csv(path, sep="\t")
    return tables, pd.DataFrame(manifest_rows)


def validate_inputs(tables: dict[str, dict[str, pd.DataFrame]]) -> None:
    for species, payload in tables.items():
        permutation = payload["group_permutation"]
        ablation = payload["group_ablation"]
        if "auroc_loss" not in ablation.columns and "delta_auroc_vs_full" in ablation.columns:
            ablation = ablation.rename(columns={"delta_auroc_vs_full": "auroc_loss"})
            payload["group_ablation"] = ablation
        single = payload["single_feature"]
        single_repeats = payload["single_feature_repeats"]
        redundancy = payload["shape_kmer"]
        required_permutation = {"feature_group", "n_repeats", "baseline_auroc", "auroc_drop_mean", "auroc_drop_sd"}
        required_ablation = {"removed_group", "test_auroc", "auroc_loss"}
        required_single = {"test_rank", "feature_name", "feature_group", "n_repeats", "auroc_drop_mean", "auroc_drop_sd"}
        required_single_repeats = {"feature_index", "feature_name", "repeat", "auroc_drop"}
        required_redundancy = {"feature_name", "gini_importance", "r2_from_kmer345_train"}
        if missing := required_permutation.difference(permutation.columns):
            raise ValueError(f"{species} group-permutation columns missing: {sorted(missing)}")
        if missing := required_ablation.difference(ablation.columns):
            raise ValueError(f"{species} ablation columns missing: {sorted(missing)}")
        if missing := required_single.difference(single.columns):
            raise ValueError(f"{species} individual-feature columns missing: {sorted(missing)}")
        if missing := required_single_repeats.difference(single_repeats.columns):
            raise ValueError(f"{species} individual-feature repeat columns missing: {sorted(missing)}")
        if missing := required_redundancy.difference(redundancy.columns):
            raise ValueError(f"{species} shape-kmer columns missing: {sorted(missing)}")
        if set(permutation["feature_group"]) != set(GROUP_ORDER) or len(permutation) != len(GROUP_ORDER):
            raise ValueError(f"{species} group-permutation table is not the expected 10 groups")
        if int(permutation["n_repeats"].min()) != 10 or int(permutation["n_repeats"].max()) != 10:
            raise ValueError(f"{species} group-permutation table does not contain exactly 10 repetitions")
        if permutation["baseline_auroc"].nunique() != 1:
            raise ValueError(f"{species} group-permutation baseline AUROC is inconsistent")
        full = ablation.loc[
            ablation["removed_group"].isna()
            | ablation["removed_group"].astype(str).isin(["None", "None (full model)"])
        ]
        if len(full) != 1 or not np.isclose(float(full.iloc[0]["auroc_loss"]), 0.0):
            raise ValueError(f"{species} ablation table lacks a valid full-model reference")
        observed_removed = set(ablation.loc[~ablation.index.isin(full.index), "removed_group"].astype(str).str.replace(" ", "_"))
        if len(ablation) != 11 or len(observed_removed) != 10:
            raise ValueError(f"{species} ablation table is not the expected full model plus 10 removals")
        if len(single) != 10 or set(single["test_rank"]) != set(range(1, 11)):
            raise ValueError(f"{species} individual-feature table is not a ranked top 10")
        if single["n_repeats"].nunique() != 1 or int(single["n_repeats"].iloc[0]) != 10:
            raise ValueError(f"{species} individual-feature table does not contain 10 repetitions")
        top_indices = set(single["feature_index"])
        selected_repeats = single_repeats.loc[single_repeats["feature_index"].isin(top_indices)]
        if len(selected_repeats) != 100 or selected_repeats.groupby("feature_index")["repeat"].nunique().ne(10).any():
            raise ValueError(f"{species} individual-feature repeats do not contain 10 values for each top feature")
        if len(redundancy) != 225 or redundancy["feature_name"].nunique() != 225:
            raise ValueError(f"{species} shape-kmer table is not the expected 225 DNA-shape features")
        if (redundancy["r2_from_kmer345_train"] < 0).any() or (redundancy["r2_from_kmer345_train"] > 1).any():
            raise ValueError(f"{species} shape-kmer R2 values fall outside [0, 1]")


def clean_feature_name(name: str) -> str:
    text = str(name)
    replacements = {
        "dnashape_": "",
        "pos_rel_": "",
        "_rel_": " at ",
        "_": " ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text.replace("-", "−")


def save(fig: plt.Figure, output_base: Path) -> None:
    fig.savefig(output_base.with_suffix(".png"), dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.025)
    fig.savefig(output_base.with_suffix(".pdf"), facecolor="white", bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def ordered_group_table(tables: dict[str, dict[str, pd.DataFrame]], role: str) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for species in SPECIES:
        table = tables[species][role].copy()
        table.insert(0, "species", species)
        parts.append(table)
    result = pd.concat(parts, ignore_index=True)
    result["group_label"] = result["feature_group"].map(GROUP_LABELS)
    result["group_order"] = result["feature_group"].map({group: index for index, group in enumerate(GROUP_ORDER)})
    return result.sort_values(["group_order", "species"], kind="stable").reset_index(drop=True)


def plot_group_permutation(source: pd.DataFrame, output_base: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.75, 3.00))
    positions = np.arange(len(GROUP_ORDER), dtype=float)
    offsets = {"ecoli": -0.19, "bsubtilis": 0.19}
    for species in SPECIES:
        part = source.loc[source["species"].eq(species)].set_index("feature_group").loc[GROUP_ORDER]
        ax.barh(
            positions + offsets[species],
            part["auroc_drop_mean"],
            height=0.32,
            color=SPECIES[species]["color"],
            edgecolor="none",
            label=SPECIES[species]["label"],
            zorder=2,
        )
        ax.errorbar(
            part["auroc_drop_mean"],
            positions + offsets[species],
            xerr=part["auroc_drop_sd"],
            fmt="none",
            ecolor="#202020",
            elinewidth=0.65,
            capsize=1.6,
            capthick=0.65,
            zorder=3,
        )
    ax.axvline(0, color="#7A7A7A", linewidth=0.65, zorder=0)
    ax.set_yticks(positions)
    ax.set_yticklabels([GROUP_LABELS[group] for group in GROUP_ORDER])
    ax.invert_yaxis()
    ax.set_xlabel("Mean test AUROC decrease after group permutation")
    ax.tick_params(direction="out", width=0.7, length=2.5)
    ax.legend(loc="lower right", fontsize=6.0, handlelength=1.1, handletextpad=0.35)
    fig.subplots_adjust(left=0.31, right=0.98, bottom=0.20, top=0.98)
    save(fig, output_base)


def format_ablation(tables: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    records: list[pd.DataFrame] = []
    aliases = {
        "DNA shape": "DNA_shape_DNAshapeR",
        "Positional nucleotide": "positional_nucleotide",
        "RNA-DNA hybrid": "RNA_DNA_hybrid_approx",
        "Stacking energy": "stacking_energy",
        "RNA hairpin/MFE": "RNA_hairpin_MFE",
        "G4 features": "G4_features_python",
        "5-mer": "kmer5",
        "4-mer": "kmer4",
        "3-mer": "kmer3",
        "GC/composition": "GC_composition",
    }
    for species in SPECIES:
        table = tables[species]["group_ablation"].copy()
        if "auroc_loss" not in table.columns and "delta_auroc_vs_full" in table.columns:
            table = table.rename(columns={"delta_auroc_vs_full": "auroc_loss"})
        table["feature_group"] = table["removed_group"].map(aliases)
        table = table.loc[table["feature_group"].notna()].copy()
        table.insert(0, "species", species)
        records.append(table)
    result = pd.concat(records, ignore_index=True)
    result["group_label"] = result["feature_group"].map(GROUP_LABELS)
    result["group_order"] = result["feature_group"].map({group: index for index, group in enumerate(GROUP_ORDER)})
    return result.sort_values(["group_order", "species"], kind="stable").reset_index(drop=True)


def plot_group_ablation(source: pd.DataFrame, output_base: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.55, 3.00))
    positions = np.arange(len(GROUP_ORDER), dtype=float)
    offsets = {"ecoli": -0.19, "bsubtilis": 0.19}
    for species in SPECIES:
        part = source.loc[source["species"].eq(species)].set_index("feature_group").loc[GROUP_ORDER]
        ax.barh(
            positions + offsets[species],
            part["auroc_loss"],
            height=0.32,
            color=SPECIES[species]["color"],
            edgecolor="none",
            label=SPECIES[species]["label"],
            zorder=2,
        )
    ax.axvline(0, color="#7A7A7A", linewidth=0.65, zorder=0)
    ax.set_yticks(positions)
    ax.set_yticklabels([GROUP_LABELS[group] for group in GROUP_ORDER])
    ax.invert_yaxis()
    ax.set_xlabel("Test AUROC decrease after group removal")
    ax.tick_params(direction="out", width=0.7, length=2.5)
    ax.legend(loc="lower right", fontsize=6.0, handlelength=1.1, handletextpad=0.35)
    fig.subplots_adjust(left=0.38, right=0.98, bottom=0.17, top=0.98)
    save(fig, output_base)


def single_feature_source(tables: dict[str, dict[str, pd.DataFrame]], species: str) -> pd.DataFrame:
    source = tables[species]["single_feature"].copy().sort_values("test_rank", kind="stable")
    source["feature_label"] = source["feature_name"].map(clean_feature_name)
    source["feature_group_label"] = source["feature_group"].map(GROUP_LABELS)
    return source


def single_feature_repeat_source(
    tables: dict[str, dict[str, pd.DataFrame]], species: str, summary: pd.DataFrame
) -> pd.DataFrame:
    repeat_source = tables[species]["single_feature_repeats"].copy()
    summary_columns = [
        "feature_index",
        "test_rank",
        "feature_label",
        "feature_group_label",
        "auroc_drop_mean",
        "auroc_drop_sd",
    ]
    source = repeat_source.merge(summary[summary_columns], on="feature_index", how="inner", validate="many_to_one")
    return source.sort_values(["test_rank", "repeat"], kind="stable").reset_index(drop=True)


def plot_single_features(source: pd.DataFrame, species: str, output_base: Path) -> None:
    summary = (
        source[["test_rank", "feature_label", "feature_index"]]
        .drop_duplicates()
        .sort_values("test_rank", kind="stable")
        .reset_index(drop=True)
    )
    fig, ax = plt.subplots(figsize=(3.75, 3.20))
    positions = np.arange(len(summary), dtype=float)
    color = SPECIES[species]["color"]
    values = [
        source.loc[source["feature_index"].eq(feature_index), "auroc_drop"].to_numpy()
        for feature_index in summary["feature_index"]
    ]
    box = ax.boxplot(
        values,
        vert=False,
        positions=positions,
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#303030", "linewidth": 0.85},
        whiskerprops={"color": color, "linewidth": 0.75},
        capprops={"color": color, "linewidth": 0.75},
        boxprops={"edgecolor": color, "linewidth": 0.75},
    )
    for patch in box["boxes"]:
        patch.set_facecolor(color)
        patch.set_alpha(0.26)
    for position, values_at_feature in zip(positions, values):
        jitter = np.linspace(-0.16, 0.16, len(values_at_feature))
        ax.scatter(values_at_feature, position + jitter, s=8, color=color, alpha=0.72, linewidths=0, zorder=3)
        ax.scatter(np.mean(values_at_feature), position, marker="D", s=15, color="#303030", edgecolor="white", linewidth=0.35, zorder=4)
    ax.axvline(0, color="#7A7A7A", linewidth=0.65, zorder=0)
    ax.set_yticks(positions)
    ax.set_yticklabels(summary["feature_label"])
    ax.invert_yaxis()
    ax.set_xlabel("Test AUROC decrease after permutation")
    ax.set_title(SPECIES[species]["label"], color=color, fontsize=7.4, fontweight="bold", pad=5)
    ax.tick_params(direction="out", width=0.7, length=2.5)
    fig.subplots_adjust(left=0.42, right=0.98, bottom=0.18, top=0.89)
    save(fig, output_base)


def shape_kmer_source(tables: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for species in SPECIES:
        part = tables[species]["shape_kmer"].copy()
        part.insert(0, "species", species)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def plot_shape_kmer(source: pd.DataFrame, output_base: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.20, 2.52))
    for species in SPECIES:
        part = source.loc[source["species"].eq(species)]
        ax.scatter(
            part["r2_from_kmer345_train"],
            part["gini_importance"],
            s=7,
            color=SPECIES[species]["color"],
            alpha=0.48,
            linewidths=0,
            zorder=2,
        )
    ax.set_xlim(-0.02, 1.02)
    ax.set_yscale("log")
    ax.set_xlabel(r"k-mer predictability of DNA shape (training $R^2$)")
    ax.set_ylabel("RF feature importance (log scale)")
    ax.text(0.98, 0.97, r"$E.\ coli$: $\rho=-0.61$", color=SPECIES["ecoli"]["color"], transform=ax.transAxes, ha="right", va="top", fontsize=6.0)
    ax.text(0.98, 0.87, r"$B.\ subtilis$: $\rho=-0.63$", color=SPECIES["bsubtilis"]["color"], transform=ax.transAxes, ha="right", va="top", fontsize=6.0)
    ax.tick_params(direction="out", width=0.7, length=2.5)
    fig.subplots_adjust(left=0.24, right=0.98, bottom=0.26, top=0.96)
    save(fig, output_base)


def write_metadata(work_dir: Path, inputs: pd.DataFrame, sources: dict[str, pd.DataFrame]) -> None:
    inputs.to_csv(work_dir / "figure3_input_manifest.tsv", sep="\t", index=False)
    assets: list[dict[str, str]] = []
    for panel, table in sources.items():
        output = work_dir / f"{panel}_source.tsv"
        table.to_csv(output, sep="\t", index=False)
        assets.append({"panel": panel, "source_data": output.name, "png": f"{panel}.png", "pdf": f"{panel}.pdf"})
    pd.DataFrame(assets).to_csv(work_dir / "figure3_asset_manifest.tsv", sep="\t", index=False)
    metadata = {
        "figure": "Figure 3 — feature dependence",
        "analysis": "Rendering only; no model fitting, feature permutation, or ablation was run by this script.",
        "model": "Formal RF seed 42 on strict500 frozen Test sets.",
        "permutation": "Group permutation bars show the mean and sample SD across 10 Test-set permutations. Individual-feature panels show all 10 Test-set permutation values, boxplots, and a diamond at the arithmetic mean.",
        "ablation": "Each ablation value is one RF refit with the indicated group removed; no error bar is shown because no refit replicate series is available.",
        "shape_kmer": "Each point is one DNA-shape feature; R2 is estimated on the frozen training split from k-mer 3/4/5 predictors.",
        "panels": list(sources),
        "style": "Independent panels, restrained species colors, no background grid or top/right spines, PNG and PDF only.",
    }
    (work_dir / "plot_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    work_dir = args.work_dir
    if not project_root.is_dir() or project_root.is_symlink():
        raise FileNotFoundError(f"Invalid project root: {project_root}")
    if work_dir.exists() or work_dir.is_symlink():
        raise FileExistsError(f"Work directory already exists: {work_dir}")
    work_dir.mkdir(parents=True)
    apply_style()
    tables, inputs = read_inputs(project_root)
    validate_inputs(tables)

    permutation = ordered_group_table(tables, "group_permutation")
    ablation = format_ablation(tables)
    ecoli_summary = single_feature_source(tables, "ecoli")
    bsubtilis_summary = single_feature_source(tables, "bsubtilis")
    ecoli_single = single_feature_repeat_source(tables, "ecoli", ecoli_summary)
    bsubtilis_single = single_feature_repeat_source(tables, "bsubtilis", bsubtilis_summary)
    redundancy = shape_kmer_source(tables)
    sources = {
        "f3_1_group_permutation": permutation,
        "f3_2_group_ablation": ablation,
        "f3_3_ecoli_top_individual_features": ecoli_single,
        "f3_4_bsubtilis_top_individual_features": bsubtilis_single,
        "f3_5_shape_kmer_redundancy": redundancy,
    }
    plot_group_permutation(permutation, work_dir / "f3_1_group_permutation")
    plot_group_ablation(ablation, work_dir / "f3_2_group_ablation")
    plot_single_features(ecoli_single, "ecoli", work_dir / "f3_3_ecoli_top_individual_features")
    plot_single_features(bsubtilis_single, "bsubtilis", work_dir / "f3_4_bsubtilis_top_individual_features")
    plot_shape_kmer(redundancy, work_dir / "f3_5_shape_kmer_redundancy")
    write_metadata(work_dir, inputs, sources)
    expected = [work_dir / f"{panel}{suffix}" for panel in sources for suffix in (".png", ".pdf")]
    if not all(path.is_file() and path.stat().st_size > 0 for path in expected):
        raise RuntimeError("At least one Figure 3 asset is missing or empty")
    (work_dir / "PLOT_COMPLETE").write_text("PASS\n", encoding="utf-8")


if __name__ == "__main__":
    main()
