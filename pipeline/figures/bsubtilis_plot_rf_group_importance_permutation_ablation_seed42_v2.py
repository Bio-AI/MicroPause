#!/usr/bin/env python3
"""Publication figure combining RF group permutation and drop-one-group ablation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from PIL import Image, ImageStat


FRIENDLY_NAMES = {
    "DNA_shape_DNAshapeR": "DNA shape",
    "positional_nucleotide": "Positional nucleotide",
    "RNA_DNA_hybrid_approx": "RNA–DNA hybrid",
    "stacking_energy": "Stacking energy",
    "RNA_hairpin_MFE": "RNA hairpin / MFE",
    "G4_features_python": "G4 features",
    "kmer5": "5-mer",
    "kmer3": "3-mer",
    "kmer4": "4-mer",
    "GC_composition": "GC / composition",
}

EXPECTED_COUNTS = {
    "DNA_shape_DNAshapeR": 225,
    "positional_nucleotide": 160,
    "RNA_DNA_hybrid_approx": 24,
    "stacking_energy": 21,
    "RNA_hairpin_MFE": 6,
    "G4_features_python": 32,
    "kmer5": 1024,
    "kmer3": 64,
    "kmer4": 256,
    "GC_composition": 15,
}

AUROC_COLOR = "#356A8A"
AUPRC_COLOR = "#D28A45"
DNA_ROW_COLOR = "#FBE9E7"
TEXT_COLOR = "#202124"
GRID_COLOR = "#E3E7EA"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--permutation-summary", required=True, type=Path)
    parser.add_argument("--permutation-repeats", required=True, type=Path)
    parser.add_argument("--ablation-summary", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def validate_inputs(
    permutation_summary: pd.DataFrame,
    permutation_repeats: pd.DataFrame,
    ablation_summary: pd.DataFrame,
) -> dict:
    required_perm_summary = {
        "feature_group", "n_features", "n_repeats", "baseline_auroc",
        "baseline_auprc", "auroc_drop_mean", "auroc_drop_sd",
        "auprc_drop_mean", "auprc_drop_sd",
    }
    required_perm_repeats = {
        "feature_group", "repeat", "n_features", "n_test",
        "baseline_auroc", "baseline_auprc", "auroc_drop", "auprc_drop",
    }
    required_ablation = {
        "model_variant", "removed_group_id", "removed_group", "removed_features",
        "remaining_features", "test_auroc", "delta_auroc_vs_full",
        "test_auprc", "delta_auprc_vs_full",
    }
    for frame, required, label in [
        (permutation_summary, required_perm_summary, "permutation summary"),
        (permutation_repeats, required_perm_repeats, "permutation repeats"),
        (ablation_summary, required_ablation, "ablation summary"),
    ]:
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Missing {label} columns: {sorted(missing)}")
        if frame.isna().any().any():
            raise ValueError(f"Missing values in {label}")

    expected_groups = set(FRIENDLY_NAMES)
    if permutation_summary.shape[0] != 10 or permutation_summary["feature_group"].duplicated().any():
        raise ValueError("Permutation summary must contain 10 unique feature groups")
    if set(permutation_summary["feature_group"]) != expected_groups:
        raise ValueError("Unexpected permutation feature-group set")
    if set(permutation_repeats["feature_group"]) != expected_groups:
        raise ValueError("Unexpected permutation-repeat feature-group set")
    if permutation_repeats.duplicated(["feature_group", "repeat"]).any():
        raise ValueError("Duplicate permutation group/repeat rows")
    repeat_counts = permutation_repeats.groupby("feature_group")["repeat"].nunique()
    if not (repeat_counts == 10).all():
        raise ValueError(f"Expected 10 repeats per group: {repeat_counts.to_dict()}")

    for group_id, expected_count in EXPECTED_COUNTS.items():
        perm_count = int(permutation_summary.set_index("feature_group").loc[group_id, "n_features"])
        if perm_count != expected_count:
            raise ValueError(f"Feature count mismatch for {group_id}")

    recomputed = permutation_repeats.groupby("feature_group").agg(
        auroc_mean=("auroc_drop", "mean"),
        auroc_sd=("auroc_drop", "std"),
        auprc_mean=("auprc_drop", "mean"),
        auprc_sd=("auprc_drop", "std"),
    )
    aligned = permutation_summary.set_index("feature_group").join(recomputed)
    for reported, calculated in [
        ("auroc_drop_mean", "auroc_mean"),
        ("auroc_drop_sd", "auroc_sd"),
        ("auprc_drop_mean", "auprc_mean"),
        ("auprc_drop_sd", "auprc_sd"),
    ]:
        if not np.allclose(aligned[reported], aligned[calculated], atol=1e-12):
            raise ValueError(f"Permutation summary mismatch: {reported}")

    full_rows = ablation_summary.loc[ablation_summary["model_variant"] == "full_model"]
    ablated = ablation_summary.loc[ablation_summary["model_variant"] != "full_model"].copy()
    if full_rows.shape[0] != 1 or ablated.shape[0] != 10:
        raise ValueError("Ablation summary must contain one full model and 10 removals")
    if ablated["removed_group_id"].duplicated().any() or set(ablated["removed_group_id"]) != expected_groups:
        raise ValueError("Unexpected ablation feature-group set")
    for group_id, expected_count in EXPECTED_COUNTS.items():
        observed = int(ablated.set_index("removed_group_id").loc[group_id, "removed_features"])
        if observed != expected_count:
            raise ValueError(f"Ablation feature count mismatch for {group_id}")

    baseline_auroc_values = permutation_repeats["baseline_auroc"].unique()
    baseline_auprc_values = permutation_repeats["baseline_auprc"].unique()
    n_test_values = permutation_repeats["n_test"].unique()
    if len(baseline_auroc_values) != 1 or len(baseline_auprc_values) != 1 or len(n_test_values) != 1:
        raise ValueError("Permutation baseline or test n is not constant")
    baseline_auroc = float(full_rows.iloc[0]["test_auroc"])
    baseline_auprc = float(full_rows.iloc[0]["test_auprc"])
    if not np.isclose(baseline_auroc, baseline_auroc_values[0], atol=1e-12):
        raise ValueError("AUROC baseline differs between analyses")
    if not np.isclose(baseline_auprc, baseline_auprc_values[0], atol=1e-12):
        raise ValueError("AUPRC baseline differs between analyses")
    if not np.allclose(
        ablated["delta_auroc_vs_full"], baseline_auroc - ablated["test_auroc"], atol=1e-12
    ):
        raise ValueError("Ablation AUROC deltas do not reproduce")
    if not np.allclose(
        ablated["delta_auprc_vs_full"], baseline_auprc - ablated["test_auprc"], atol=1e-12
    ):
        raise ValueError("Ablation AUPRC deltas do not reproduce")

    return {
        "n_feature_groups": 10,
        "permutation_repeats_per_group": 10,
        "n_test": int(n_test_values[0]),
        "baseline_auroc": baseline_auroc,
        "baseline_auprc": baseline_auprc,
        "ablation_seed": 42,
    }


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "axes.labelsize": 7.5,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })


def value_label(ax: plt.Axes, value: float, y: float, x_range: float) -> None:
    offset = x_range * 0.014
    if value >= 0:
        x, ha = value + offset, "left"
    else:
        x, ha = value - offset, "right"
    ax.text(x, y, f"{value:.4f}", va="center", ha=ha, fontsize=5.6, color="#45515A")


def create_figure(
    permutation_summary: pd.DataFrame,
    ablation_summary: pd.DataFrame,
    meta: dict,
) -> tuple[plt.Figure, pd.DataFrame, pd.DataFrame]:
    ordered_perm = permutation_summary.sort_values("auroc_drop_mean", ascending=False).reset_index(drop=True)
    groups = ordered_perm["feature_group"].tolist()
    rank_map = {group: i + 1 for i, group in enumerate(groups)}
    ordered_perm.insert(0, "rank", np.arange(1, 11))
    ordered_perm.insert(2, "display_name", ordered_perm["feature_group"].map(FRIENDLY_NAMES))

    ablated = ablation_summary.loc[ablation_summary["model_variant"] != "full_model"].copy()
    ablated["rank"] = ablated["removed_group_id"].map(rank_map)
    ablated["display_name"] = ablated["removed_group_id"].map(FRIENDLY_NAMES)
    ordered_ablation = ablated.sort_values("rank").reset_index(drop=True)

    y = np.arange(10)
    height = 0.27
    offset = 0.16
    fig, (ax_perm, ax_ablation) = plt.subplots(
        1, 2, figsize=(7.205, 4.72), sharey=True,
        gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.08},
    )
    fig.subplots_adjust(left=0.285, right=0.985, bottom=0.16, top=0.84)

    for ax in (ax_perm, ax_ablation):
        ax.axhspan(-0.47, 0.47, color=DNA_ROW_COLOR, alpha=0.88, zorder=0)
        ax.axvline(0, color="#6D7479", linewidth=0.75, linestyle=(0, (2, 2)), zorder=1)
        ax.grid(axis="x", color=GRID_COLOR, linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=3, width=0.7)

    perm_auroc = ordered_perm["auroc_drop_mean"].to_numpy()
    perm_auprc = ordered_perm["auprc_drop_mean"].to_numpy()
    perm_auroc_sd = ordered_perm["auroc_drop_sd"].to_numpy()
    perm_auprc_sd = ordered_perm["auprc_drop_sd"].to_numpy()
    ax_perm.barh(y - offset, perm_auroc, height=height, color=AUROC_COLOR, alpha=0.88, zorder=2)
    ax_perm.barh(y + offset, perm_auprc, height=height, color=AUPRC_COLOR, alpha=0.88, zorder=2)
    ax_perm.errorbar(
        perm_auroc, y - offset, xerr=perm_auroc_sd, fmt="none", ecolor="#27333B",
        elinewidth=0.7, capsize=1.7, capthick=0.7, zorder=3,
    )
    ax_perm.errorbar(
        perm_auprc, y + offset, xerr=perm_auprc_sd, fmt="none", ecolor="#27333B",
        elinewidth=0.7, capsize=1.7, capthick=0.7, zorder=3,
    )
    ax_perm.set_xlim(-0.004, 0.178)
    for yi, value in enumerate(perm_auroc):
        if max(abs(float(perm_auroc[yi])), abs(float(perm_auprc[yi]))) >= 0.003:
            value_label(ax_perm, float(value), yi - offset, 0.182)
    for yi, value in enumerate(perm_auprc):
        if max(abs(float(perm_auroc[yi])), abs(float(perm_auprc[yi]))) >= 0.003:
            value_label(ax_perm, float(value), yi + offset, 0.182)

    abl_auroc = ordered_ablation["delta_auroc_vs_full"].to_numpy()
    abl_auprc = ordered_ablation["delta_auprc_vs_full"].to_numpy()
    ax_ablation.barh(y - offset, abl_auroc, height=height, color=AUROC_COLOR, alpha=0.88, zorder=2)
    ax_ablation.barh(y + offset, abl_auprc, height=height, color=AUPRC_COLOR, alpha=0.88, zorder=2)
    ax_ablation.set_xlim(-0.0065, 0.0225)
    for yi, value in enumerate(abl_auroc):
        if abs(float(value)) >= 0.0005:
            value_label(ax_ablation, float(value), yi - offset, 0.029)
    for yi, value in enumerate(abl_auprc):
        if abs(float(value)) >= 0.0005:
            value_label(ax_ablation, float(value), yi + offset, 0.029)

    labels = [
        f"{FRIENDLY_NAMES[group]}  ({EXPECTED_COUNTS[group]})"
        for group in groups
    ]
    ax_perm.set_yticks(y)
    ax_perm.set_yticklabels(labels)
    ax_perm.invert_yaxis()
    for tick, group in zip(ax_perm.get_yticklabels(), groups):
        if group == "DNA_shape_DNAshapeR":
            tick.set_fontweight("bold")
            tick.set_color("#9B3035")
    ax_ablation.tick_params(axis="y", left=False, labelleft=False)

    ax_perm.set_title("Permutation importance\nTest-set shuffling; mean ± SD, 10 repeats", loc="left", pad=9)
    ax_ablation.set_title("Drop-one-group ablation\nRF retrained after removal; seed 42", loc="left", pad=9)
    ax_perm.set_xlabel("Metric decrease from full RF")
    ax_ablation.set_xlabel("Metric decrease from full RF")
    ax_perm.text(-0.075, 1.105, "a", transform=ax_perm.transAxes, fontsize=9.5, fontweight="bold", va="top")
    ax_ablation.text(-0.075, 1.105, "b", transform=ax_ablation.transAxes, fontsize=9.5, fontweight="bold", va="top")

    legend_handles = [
        Patch(facecolor=AUROC_COLOR, edgecolor="none", label="AUROC"),
        Patch(facecolor=AUPRC_COLOR, edgecolor="none", label="AUPRC"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.66, 0.985),
        ncol=2, handlelength=1.7, columnspacing=1.6, fontsize=7.2,
    )
    fig.text(
        0.985, 0.025,
        (
            f"Full RF: AUROC = {meta['baseline_auroc']:.4f}; "
            f"AUPRC = {meta['baseline_auprc']:.4f}; fixed test set n = {meta['n_test']:,}"
        ),
        ha="right", va="bottom", fontsize=6.2, color="#59636B",
    )
    return fig, ordered_perm, ordered_ablation


def combined_source_data(ordered_perm: pd.DataFrame, ordered_ablation: pd.DataFrame) -> pd.DataFrame:
    records = []
    ablation_by_group = ordered_ablation.set_index("removed_group_id")
    for row in ordered_perm.itertuples(index=False):
        group = row.feature_group
        ablation_row = ablation_by_group.loc[group]
        for metric in ("AUROC", "AUPRC"):
            metric_lower = metric.lower()
            records.append({
                "rank": int(row.rank),
                "feature_group": group,
                "display_name": FRIENDLY_NAMES[group],
                "n_features": int(row.n_features),
                "analysis": "group_permutation",
                "metric": metric,
                "metric_decrease": float(getattr(row, f"{metric_lower}_drop_mean")),
                "sd": float(getattr(row, f"{metric_lower}_drop_sd")),
                "n_repeats": int(row.n_repeats),
            })
            records.append({
                "rank": int(row.rank),
                "feature_group": group,
                "display_name": FRIENDLY_NAMES[group],
                "n_features": int(row.n_features),
                "analysis": "drop_one_group_ablation",
                "metric": metric,
                "metric_decrease": float(ablation_row[f"delta_{metric_lower}_vs_full"]),
                "sd": np.nan,
                "n_repeats": 1,
            })
    return pd.DataFrame(records)


def save_outputs(
    fig: plt.Figure,
    output_dir: Path,
    work_dir: Path,
    permutation_summary: pd.DataFrame,
    permutation_repeats: pd.DataFrame,
    ablation_summary: pd.DataFrame,
    ordered_perm: pd.DataFrame,
    ordered_ablation: pd.DataFrame,
    meta: dict,
    input_paths: list[Path],
) -> None:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite final output: {output_dir}")
    if work_dir.exists():
        raise FileExistsError(f"Refusing to reuse work directory: {work_dir}")
    work_dir.mkdir(mode=0o750, parents=False)
    stem = work_dir / "bsubtilis_rf_group_importance_permutation_ablation"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(
        stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight", facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    ordered_perm.to_csv(work_dir / "figure_source_permutation_summary.tsv", sep="\t", index=False)
    permutation_repeats.merge(
        ordered_perm[["feature_group", "rank", "display_name"]], on="feature_group", how="left", validate="many_to_one"
    ).sort_values(["rank", "repeat"]).to_csv(
        work_dir / "figure_source_permutation_repeats.tsv", sep="\t", index=False
    )
    ordered_ablation.to_csv(work_dir / "figure_source_ablation_summary.tsv", sep="\t", index=False)
    combined_source_data(ordered_perm, ordered_ablation).to_csv(
        work_dir / "figure_source_combined_long.tsv", sep="\t", index=False
    )

    legend_en = (
        "Fig. X | DNA shape leads feature-group importance in Bacillus subtilis. "
        "a Joint group permutation importance in the fixed independent test set "
        f"(n = {meta['n_test']:,}). Each feature group was shuffled together 10 times; "
        "bars show the mean decrease from the unpermuted Random Forest and error bars show "
        "the standard deviation across permutation repeats. These repeats quantify shuffle "
        "variability on one fixed test set and are not independent biological replicates. "
        "b Drop-one-group ablation using the same frozen train/validation/test split. The RF "
        "was retrained from scratch with fixed hyperparameters and seed 42 after each feature "
        "group was removed; therefore, no error bars are shown. Positive values indicate a "
        "loss relative to the full model, whereas small negative values indicate marginal "
        "improvement after retraining and do not establish a detrimental biological effect. "
        f"The full RF achieved AUROC = {meta['baseline_auroc']:.4f} and AUPRC = "
        f"{meta['baseline_auprc']:.4f}. Source data are provided as tab-separated files.\n"
    )
    legend_zh = (
        "图X｜DNA shape是枯草芽孢杆菌中排名第一的特征组。a，在固定独立测试集上，"
        "每个特征组整体置换10次；柱表示相对完整RF的平均性能下降，误差线表示10次置换的SD。"
        "置换重复反映同一测试集上的随机打乱波动，并不是10个生物学重复。b，在同一冻结划分上，"
        "每次删除一个特征组后使用固定超参数和seed 42从头训练RF，因此没有误差线。正值表示性能下降；"
        "很小的负值表示重新训练后出现轻微改善，不能据此断言该特征具有有害的生物学作用。\n"
    )
    (work_dir / "figure_legend_en.txt").write_text(legend_en, encoding="utf-8")
    (work_dir / "figure_legend_zh.txt").write_text(legend_zh, encoding="utf-8")

    contract = {
        "core_conclusion": "DNA shape is the leading B. subtilis feature group in both permutation and retrained ablation analyses.",
        "figure_archetype": "quantitative grid",
        "role": "feature attribution and robustness",
        "backend": "Python/matplotlib only",
        "final_size_mm": {"width": 183.0, "height": 119.9},
        "panel_map": {
            "a": "Group permutation: mean AUROC/AUPRC decrease plus SD across 10 shuffles.",
            "b": "Drop-one-group RF retraining: AUROC/AUPRC decrease for seed 42.",
        },
        "review_risks": [
            "Panel a and panel b use different x-axis ranges; they should not be compared by bar length across panels.",
            "Ablation is a fixed seed-42 analysis and does not provide seed-to-seed uncertainty.",
            "Negative ablation deltas are small retraining gains and are not evidence of a harmful biological feature.",
            "Feature groups are correlated, so importance values are not additive or causal effects.",
        ],
    }
    write_json(work_dir / "figure_contract.json", contract)

    png_path = stem.with_suffix(".png")
    with Image.open(png_path) as image:
        gray = image.convert("L")
        stats = ImageStat.Stat(gray)
        extrema = gray.getextrema()
        png_width, png_height = image.size
    svg_text = stem.with_suffix(".svg").read_text(encoding="utf-8")
    qa = {
        "status": "PASS",
        "png_width_px": png_width,
        "png_height_px": png_height,
        "png_mean_grayscale": float(stats.mean[0]),
        "png_grayscale_min": int(extrema[0]),
        "png_grayscale_max": int(extrema[1]),
        "nonblank_pixel_check": bool(extrema[0] < 245 and extrema[1] > 250),
        "svg_editable_text_check": "<text" in svg_text,
        "exports_present": {
            suffix: stem.with_suffix(suffix).is_file()
            for suffix in (".png", ".tiff", ".pdf", ".svg")
        },
        "manual_visual_qa_required": True,
    }
    if not qa["nonblank_pixel_check"] or not qa["svg_editable_text_check"] or not all(qa["exports_present"].values()):
        raise RuntimeError(f"Automated figure QA failed: {qa}")
    write_json(work_dir / "automated_qa.json", qa)

    metadata = {
        "status": "PASS",
        "analysis": "Combined B. subtilis RF group permutation and drop-one-group ablation figure",
        "inputs": {str(path): sha256(path) for path in input_paths},
        "baseline": meta,
        "python": sys.version,
        "platform": platform.platform(),
        "matplotlib_version": mpl.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "output_sha256": {
            path.name: sha256(path)
            for path in work_dir.iterdir()
            if path.is_file() and path.name not in {"figure_metadata.json", "FIGURE_COMPLETE"}
        },
    }
    write_json(work_dir / "figure_metadata.json", metadata)
    (work_dir / "FIGURE_COMPLETE").write_text("PASS\n", encoding="utf-8")
    if output_dir.exists():
        raise FileExistsError(f"Final output appeared during run: {output_dir}")
    os.replace(work_dir, output_dir)


def main() -> None:
    args = parse_args()
    input_paths = [args.permutation_summary, args.permutation_repeats, args.ablation_summary]
    for path in input_paths:
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"Input must be a regular non-symlink file: {path}")
    output_dir = args.output_dir.resolve()
    work_dir = args.work_dir.resolve()
    if output_dir.parent != work_dir.parent:
        raise RuntimeError("Final and work directories must share one parent")
    if not str(output_dir).startswith("/data/szhao_data/03_Bacterial/species/bsubtilis/"):
        raise RuntimeError("Output escaped approved B. subtilis tree")

    permutation_summary = pd.read_csv(args.permutation_summary, sep="\t")
    permutation_repeats = pd.read_csv(args.permutation_repeats, sep="\t")
    ablation_summary = pd.read_csv(args.ablation_summary, sep="\t")
    meta = validate_inputs(permutation_summary, permutation_repeats, ablation_summary)
    configure_style()
    fig, ordered_perm, ordered_ablation = create_figure(permutation_summary, ablation_summary, meta)
    save_outputs(
        fig, output_dir, work_dir, permutation_summary, permutation_repeats,
        ablation_summary, ordered_perm, ordered_ablation, meta, input_paths,
    )
    print(json.dumps({"status": "PASS", "output_dir": str(output_dir), **meta}, sort_keys=True))


if __name__ == "__main__":
    main()
