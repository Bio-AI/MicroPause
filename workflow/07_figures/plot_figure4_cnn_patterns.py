#!/usr/bin/env python3
"""Render the five source panels for Figure 4 from frozen CNN interpretation results.

The script does not train models or rediscover motifs.  It reads the formal
seed-42 DeepSHAP, validation-to-test TF-MoDISco comparison, and HCR enrichment
tables, then writes standalone PNG/PDF panels and small source-data tables.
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
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D


ROOT_DEFAULT = Path("/data/szhao_data/03_xijun")
ECOLI_BLUE = "#4C78A8"
BSUB_RED = "#C44E52"
BASE_COLOURS = {"A": "#3B7C6E", "C": "#4C78A8", "G": "#C44E52", "T": "#B48A4A"}
GREY = "#5E666E"


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3, width=0.7, color="#242424")


def save_pair(fig: plt.Figure, out: Path, name: str) -> None:
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"{name}.{suffix}", dpi=350)
    plt.close(fig)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def species_paths(root: Path, species: str) -> dict[str, Path]:
    cnn = root / "05_results" / "02_models" / species / "cnn" / "seed42"
    return {
        "deepshap": cnn / "deepshap_formal_val_test_v1",
        "comparison": cnn / "tfmodisco_validation_test_comparison_v1" / "validation_motif_test_confirmation_summary.tsv",
    }


def load_position_profiles(root: Path) -> pd.DataFrame:
    frames = []
    for species in ("ecoli", "bsubtilis"):
        table = species_paths(root, species)["deepshap"] / "deepshap_formal_val_test_position_comparison.tsv"
        data = pd.read_csv(table, sep="\t")
        frames.append(data.assign(species=species))
    return pd.concat(frames, ignore_index=True)


def panel_deepshap(profiles: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(4.7, 3.65), sharex=True)
    for ax, species, label, colour in zip(
        axes,
        ("ecoli", "bsubtilis"),
        (r"$\it{E.\ coli}$", r"$\it{B.\ subtilis}$"),
        (ECOLI_BLUE, BSUB_RED),
    ):
        data = profiles.loc[profiles["species"].eq(species)].sort_values("relative_position")
        ax.plot(data["relative_position"], data["val_mean_abs_additive_contribution"], color=colour, lw=1.25, label="Validation")
        ax.plot(data["relative_position"], data["test_mean_abs_additive_contribution"], color=colour, lw=1.25, ls="--", dashes=(3, 2), label="Test")
        ax.axvline(0, color="#7A7A7A", lw=0.8, ls="--", zorder=0)
        ax.text(0.01, 0.94, label, color=colour, fontweight="bold", fontsize=7, transform=ax.transAxes, va="top")
        ax.legend(
            frameon=False,
            loc="upper left",
            bbox_to_anchor=(0.01, 0.88),
            borderaxespad=0,
            handlelength=1.8,
            fontsize=5.8,
        )
        clean_axes(ax)
        ax.set_ylabel("Mean |DeepSHAP|")
    axes[-1].set_xlabel("Position relative to shared summit (nt)")
    axes[-1].set_xlim(-100, 100)
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.14, top=0.98, hspace=0.18)
    save_pair(fig, out, "f4_1_deepshap_position_profiles")


def _matrix(bundle: np.lib.npyio.NpzFile, species: str, split: str, pattern: int) -> tuple[np.ndarray, np.ndarray]:
    prefix = f"{species}__{split}__p{pattern}"
    contribution = np.asarray(bundle[f"{prefix}__c"], dtype=float)
    positions = np.asarray(bundle[f"{prefix}__pos"], dtype=float)
    if contribution.ndim != 2:
        raise ValueError(f"Unexpected contribution shape for {prefix}: {contribution.shape}")
    if contribution.shape[1] != 4 and contribution.shape[0] == 4:
        contribution = contribution.T
    if contribution.shape[1] != 4 or contribution.shape[0] != positions.size:
        raise ValueError(f"Contribution/position mismatch for {prefix}: {contribution.shape}, {positions.shape}")
    return contribution, positions


def _draw_letter(ax: plt.Axes, base: str, x: float, y: float, height: float) -> None:
    if height <= 0:
        return
    glyph = TextPath((0, 0), base, size=1, prop=FontProperties(family="DejaVu Sans", weight="bold"))
    bounds = glyph.get_extents()
    transform = Affine2D().scale(0.72 / bounds.width, height / bounds.height).translate(x - 0.36, y) + ax.transData
    ax.add_patch(PathPatch(glyph, transform=transform, color=BASE_COLOURS[base], lw=0))


def _draw_signed_logo(ax: plt.Axes, contribution: np.ndarray, positions: np.ndarray, ymax: float) -> None:
    bases = np.array(["A", "C", "G", "T"])
    for x, values in zip(positions, contribution):
        positive = [(base, value) for base, value in zip(bases, values) if value > 0]
        negative = [(base, -value) for base, value in zip(bases, values) if value < 0]
        cursor = 0.0
        for base, height in sorted(positive, key=lambda item: item[1]):
            _draw_letter(ax, base, x, cursor, height)
            cursor += height
        cursor = 0.0
        for base, height in sorted(negative, key=lambda item: item[1]):
            cursor -= height
            _draw_letter(ax, base, x, cursor, height)
    ax.axhline(0, color="#808080", lw=0.55, zorder=-1)
    ax.axvline(0, color="#808080", lw=0.55, ls="--", zorder=-1)
    ax.set_xlim(float(positions.min()) - 1.0, float(positions.max()) + 1.0)
    ax.set_ylim(-ymax, ymax)
    ticks = [value for value in (-10, -5, 0, 5) if positions.min() <= value <= positions.max()]
    ax.set_xticks(ticks)
    clean_axes(ax)


REPRESENTATIVE_PATTERNS = {"ecoli": (0, 6), "bsubtilis": (0, 1)}


def panel_logo_pairs(root: Path, comparisons: pd.DataFrame, out: Path, species: str, name: str) -> pd.DataFrame:
    bundle_path = root / "05_results" / "06_figure_source_data" / "figure4" / "figure4bc_contrib_matrices.npz"
    bundle = np.load(bundle_path, allow_pickle=False)
    comparison = comparisons.loc[comparisons["species"].eq(species)].set_index("validation_pattern")
    rows = []
    for pattern in REPRESENTATIVE_PATTERNS[species]:
        summary = comparison.loc[f"pattern_{pattern}"]
        if not bool(summary["independently_confirmed"]) or not bool(summary["strong_one_to_one_replication"]):
            raise ValueError(f"Representative {species} pattern_{pattern} lacks independent one-to-one confirmation")
        test_pattern = int(str(summary["best_test_pattern"]).rsplit("_", maxsplit=1)[1])
        for split, rendered_pattern in (("val", pattern), ("test", test_pattern)):
            contribution, positions = _matrix(bundle, species, split, rendered_pattern)
            rows.append((summary, pattern, split, rendered_pattern, contribution, positions))
    ymax = float(max(np.abs(row[4]).sum(axis=1).max() for row in rows) * 1.08)
    fig, axes = plt.subplots(2, 2, figsize=(4.7, 3.35), sharex=True, sharey=True)
    for col, heading in enumerate(("Validation", "Test")):
        axes[0, col].set_title(heading, fontsize=7, fontweight="bold", pad=3)
    records = []
    for row_index, pattern in enumerate(REPRESENTATIVE_PATTERNS[species]):
        for col, split in enumerate(("val", "test")):
            summary, _, _, rendered_pattern, contribution, positions = next(
                row for row in rows if row[1] == pattern and row[2] == split
            )
            ax = axes[row_index, col]
            _draw_signed_logo(ax, contribution, positions, ymax)
            ax.tick_params(axis="x", labelsize=5.8, pad=1)
            if row_index == 1:
                ax.set_xlabel("Position relative to summit (nt)", fontsize=6.3)
                ax.tick_params(axis="x", labelbottom=True)
            else:
                ax.tick_params(axis="x", labelbottom=False)
            if col == 0:
                ax.set_ylabel("CNN contribution", fontsize=6.3)
                ax.text(-0.22, 0.50, f"Pattern {row_index + 1}", transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=6.1, color=GREY)
            else:
                ax.set_yticklabels([])
            n_value = int(summary["validation_n_seqlets"] if split == "val" else summary["test_n_seqlets"])
            ax.text(0.03, 0.91, f"n = {n_value:,}", transform=ax.transAxes, ha="left", va="top", fontsize=5.5, color=GREY)
            if split == "test":
                colour = ECOLI_BLUE if species == "ecoli" else BSUB_RED
                ax.text(0.97, 0.91, f"r = {summary['pause_aligned_contribution_pearson']:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color=colour)
            for position, values in zip(positions, contribution):
                for base, signed_value in zip(("A", "C", "G", "T"), values):
                    records.append(
                        {
                            "species": species,
                            "selection_rule": "two pre-specified independently Test-confirmed one-to-one pattern pairs retained from the formal Figure 4 design",
                            "representative_rank": row_index + 1,
                            "validation_pattern": summary.name,
                            "test_pattern": summary["best_test_pattern"],
                            "rendered_pattern": f"pattern_{rendered_pattern}",
                            "partition": "validation" if split == "val" else "test",
                            "position": float(position),
                            "base": base,
                            "signed_contribution": float(signed_value),
                            "shared_y_limit": ymax,
                            "validation_n_seqlets": int(summary["validation_n_seqlets"]),
                            "test_n_seqlets": int(summary["test_n_seqlets"]),
                            "contribution_profile_pearson_r": float(summary["pause_aligned_contribution_pearson"]),
                        }
                    )
    colour = ECOLI_BLUE if species == "ecoli" else BSUB_RED
    label = r"$\it{E.\ coli}$" if species == "ecoli" else r"$\it{B.\ subtilis}$"
    fig.text(0.50, 0.985, label, color=colour, va="top", ha="center", fontweight="bold", fontsize=7)
    fig.subplots_adjust(left=0.17, right=0.99, bottom=0.13, top=0.84, wspace=0.15, hspace=0.33)
    save_pair(fig, out, name)
    return pd.DataFrame.from_records(records)


def panel_replication(comparisons: pd.DataFrame, out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = comparisons.copy()
    data["species_label"] = data["species"].map({"ecoli": r"$\it{E.\ coli}$", "bsubtilis": r"$\it{B.\ subtilis}$"})
    fractions = (
        data.groupby("species", sort=False)["independently_confirmed"]
        .agg(patterns="size", confirmed="sum")
        .reset_index()
    )
    fractions["fraction"] = fractions["confirmed"] / fractions["patterns"]
    fractions["label"] = fractions.apply(lambda row: f"{int(row.confirmed)}/{int(row.patterns)}", axis=1)
    confirmed = data.loc[data["independently_confirmed"].astype(bool)].copy()
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.25), gridspec_kw={"width_ratios": [0.82, 1.18]})
    colours = {"ecoli": ECOLI_BLUE, "bsubtilis": BSUB_RED}
    for i, row in fractions.reset_index(drop=True).iterrows():
        axes[0].bar(i, row["fraction"] * 100, width=0.58, color=colours[row["species"]])
        axes[0].text(i, row["fraction"] * 100 + 3.0, row["label"], ha="center", va="bottom", fontsize=7, fontweight="bold")
    axes[0].set_xticks([0, 1], [r"$\it{E.\ coli}$", r"$\it{B.\ subtilis}$"])
    axes[0].set_ylim(0, 112)
    axes[0].set_yticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel("Test-confirmed patterns (%)")
    clean_axes(axes[0])
    for i, species in enumerate(("ecoli", "bsubtilis")):
        subset = confirmed.loc[confirmed["species"].eq(species)].copy()
        offsets = np.linspace(-0.10, 0.10, len(subset)) if len(subset) > 1 else np.array([0.0])
        x = i + np.random.default_rng(20260813 + i).permutation(offsets)
        is_strong = subset["strong_one_to_one_replication"].astype(bool).to_numpy()
        axes[1].scatter(x[~is_strong], subset.loc[~is_strong, "pause_aligned_contribution_pearson"], s=24, facecolors="white", edgecolors=colours[species], linewidths=0.9, zorder=3)
        axes[1].scatter(x[is_strong], subset.loc[is_strong, "pause_aligned_contribution_pearson"], s=24, color=colours[species], linewidths=0, zorder=3)
        median = subset["pause_aligned_contribution_pearson"].median()
        axes[1].plot([i - 0.19, i + 0.19], [median, median], color=colours[species], lw=1.3)
        axes[1].text(i, 0.505, f"median {median:.3f}", ha="center", va="bottom", color=colours[species], fontsize=6.4)
    axes[1].set_xticks([0, 1], [r"$\it{E.\ coli}$", r"$\it{B.\ subtilis}$"])
    axes[1].set_xlim(-0.48, 1.48)
    axes[1].set_ylim(0.48, 1.02)
    axes[1].set_ylabel("Contribution-profile correlation r")
    clean_axes(axes[1])
    fig.subplots_adjust(left=0.11, right=0.99, bottom=0.26, top=0.98, wspace=0.46)
    save_pair(fig, out, "f4_4_pattern_replication")
    return fractions, confirmed


def panel_hcr(enrichment: pd.DataFrame, out: Path) -> pd.DataFrame:
    data = enrichment.loc[enrichment["test_confirmed"].astype(bool)].copy()
    if data.shape[0] != 2:
        raise ValueError(f"Expected one test-confirmed HCR motif per species, found {data.shape[0]}")
    data = data.set_index("species").loc[["ecoli", "bsubtilis"]].reset_index()
    fig, ax = plt.subplots(figsize=(4.7, 2.35))
    y = np.array([3.0, 2.55, 1.0, 0.55])
    rows = []
    for idx, row in data.iterrows():
        colour = ECOLI_BLUE if row["species"] == "ecoli" else BSUB_RED
        for partition, yy, filled in (("validation", y[idx * 2], False), ("test", y[idx * 2 + 1], True)):
            odds = row[f"{partition}_haldane_odds_ratio"]
            low = row[f"{partition}_block_bootstrap_or_ci95_low"]
            high = row[f"{partition}_block_bootstrap_or_ci95_high"]
            ax.errorbar(
                odds,
                yy,
                xerr=[[odds - low], [high - odds]],
                fmt="o",
                markersize=5.1,
                color=colour,
                markerfacecolor=colour if filled else "white",
                markeredgewidth=1.15,
                lw=1.05,
                capsize=2.2,
                zorder=3,
            )
            rows.append({"species": row["species"], "partition": partition, "consensus": row["consensus"], "odds_ratio": odds, "block_bootstrap_ci95_low": low, "block_bootstrap_ci95_high": high, "bh_q": row[f"{partition}_fisher_bh_q"]})
            ax.text(
                high + 0.10,
                yy,
                f"{odds:.1f}",
                color=colour,
                fontsize=6.0,
                va="center",
                fontweight="bold" if partition == "test" else "normal",
            )
    ax.axvline(1.0, color="#808080", lw=0.75, ls="--", zorder=0)
    ax.text(1.0, 3.45, "OR = 1", ha="center", va="bottom", fontsize=5.7, color="#808080")
    ax.set_xlim(0.7, 8.2)
    ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8])
    ax.set_yticks(
        [2.775, 0.775],
        [r"$\it{E.\ coli}$" + "\nCGCAGTACTGCG", r"$\it{B.\ subtilis}$" + "\nACAAACTCCTCC"],
    )
    ax.set_xlabel("Motif odds ratio (pause-positive vs matched-negative)", fontsize=6.8, labelpad=4)
    clean_axes(ax)
    from matplotlib.lines import Line2D

    ax.legend(
        [Line2D([0], [0], marker="o", color="none", markerfacecolor=GREY, markeredgecolor=GREY, markersize=4.5), Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=GREY, markersize=4.5)],
        ["Test", "Validation"],
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(0.99, 0.03),
        handletextpad=0.3,
        fontsize=6.0,
    )
    fig.subplots_adjust(left=0.31, right=0.99, bottom=0.25, top=0.95)
    save_pair(fig, out, "f4_5_hcr_motif_enrichment")
    return pd.DataFrame.from_records(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.out or root / "05_results" / "06_figure_source_data" / "figure4"
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Figure 4 staging directory is not empty: {out}")
    style()
    comparisons = []
    for species in ("ecoli", "bsubtilis"):
        comparisons.append(pd.read_csv(species_paths(root, species)["comparison"], sep="\t").assign(species=species))
    comparison = pd.concat(comparisons, ignore_index=True)
    profiles = load_position_profiles(root)
    panel_deepshap(profiles, out)
    ecoli_logo = panel_logo_pairs(root, comparison, out, "ecoli", "f4_2_ecoli_contribution_patterns")
    bsub_logo = panel_logo_pairs(root, comparison, out, "bsubtilis", "f4_3_bsubtilis_contribution_patterns")
    fractions, confirmed = panel_replication(comparison, out)
    hcr_path = root / "05_results" / "04_cross_species" / "hcr_confirmation" / "test_confirmed_hcr_motifs.tsv"
    hcr = pd.read_csv(hcr_path, sep="\t")
    hcr_source = panel_hcr(hcr, out)
    profiles.to_csv(out / "f4_1_deepshap_position_profiles_source.tsv", sep="\t", index=False)
    pd.concat([ecoli_logo, bsub_logo], ignore_index=True).to_csv(out / "f4_2_f4_3_pattern_logo_source.tsv", sep="\t", index=False)
    fractions.to_csv(out / "f4_4_confirmation_fraction_source.tsv", sep="\t", index=False)
    confirmed.to_csv(out / "f4_4_confirmed_pattern_correlation_source.tsv", sep="\t", index=False)
    hcr_source.to_csv(out / "f4_5_hcr_motif_enrichment_source.tsv", sep="\t", index=False)
    input_paths = [
        species_paths(root, "ecoli")["deepshap"] / "deepshap_formal_val_test_position_comparison.tsv",
        species_paths(root, "bsubtilis")["deepshap"] / "deepshap_formal_val_test_position_comparison.tsv",
        species_paths(root, "ecoli")["comparison"],
        species_paths(root, "bsubtilis")["comparison"],
        root / "05_results" / "06_figure_source_data" / "figure4" / "figure4bc_contrib_matrices.npz",
        hcr_path,
    ]
    pd.DataFrame({"input_path": [str(path) for path in input_paths], "sha256": [sha256(path) for path in input_paths]}).to_csv(out / "figure4_input_manifest.tsv", sep="\t", index=False)
    script_path = Path(__file__).resolve()
    (out / "source_code.sha256").write_text(f"{sha256(script_path)}  {script_path.name}\n", encoding="utf-8")
    (out / "plot_metadata.json").write_text(
        json.dumps(
            {
                "style": "restrained NAR-inspired standalone panels",
                "cnn_seed": 42,
                "f4_1": "each species panel contains its own Validation/Test line-style key",
                "f4_2_f4_3": "two pre-specified independently Test-confirmed one-to-one pattern pairs per species; signed CNN contribution logos",
                "f4_4": "deterministic rank-independent horizontal jitter",
                "f4_5": "Validation/Test odds-ratio forest plot with 50-kb block-bootstrap confidence intervals; only Test odds ratios are labeled directly",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (out / "PLOT_COMPLETE").write_text("PASS\n", encoding="utf-8")


if __name__ == "__main__":
    main()
