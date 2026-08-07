#!/usr/bin/env python3
"""Add the missing antisense-versus-intergenic contrast to all broad-context panels."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

import codex_gene_structure_pausing_refined_v2 as refined


OUTDIR = refined.base.BASE / "results/gene_structure_pausing_broad_allpairs_v1"
WORKDIR = refined.base.BASE / "results/gene_structure_pausing_broad_allpairs_v1.work"
CONTEXTS = refined.BROAD_CONTEXTS
LABELS = refined.BROAD_LABELS
COLORS = refined.COLORS
CONTRASTS = [
    ("antisense_gene_body", "gene_body"),
    ("intergenic_unannotated", "gene_body"),
    ("antisense_gene_body", "intergenic_unannotated"),
]


def compute_missing_contrast(species, block_rows, pauses):
    n_blocks = int(block_rows["block_id"].max()) + 1
    counts = np.zeros((n_blocks, len(CONTEXTS)), dtype=np.int64)
    covered = np.zeros_like(counts)
    signals = [[np.empty(0, dtype=float) for _ in CONTEXTS] for _ in range(n_blocks)]
    for ci, context in enumerate(CONTEXTS):
        current = block_rows.loc[block_rows["context"] == context].set_index("block_id")
        index = current.index.astype(int)
        counts[index, ci] = current["pause_count"].astype(int)
        covered[index, ci] = current["covered_positions"].astype(int)
        subset = pauses.loc[pauses["plot_context"] == context]
        for block, group in subset.groupby("block_id"):
            signals[int(block)][ci] = group["log2_summit_signal_plus1"].astype(float).to_numpy()

    index = {context: i for i, context in enumerate(CONTEXTS)}
    anti_i = index["antisense_gene_body"]
    inter_i = index["intergenic_unannotated"]
    observed_rates = counts.sum(axis=0) / covered.sum(axis=0) * 1_000.0
    observed_log_rr = float(np.log(observed_rates[anti_i] / observed_rates[inter_i]))
    anti_median = float(pauses.loc[pauses["plot_context"] == "antisense_gene_body", "log2_summit_signal_plus1"].median())
    inter_median = float(pauses.loc[pauses["plot_context"] == "intergenic_unannotated", "log2_summit_signal_plus1"].median())
    observed_strength_diff = anti_median - inter_median

    rng = np.random.default_rng(refined.SEED)
    log_rr_boot = np.full(refined.N_BOOT, np.nan)
    strength_boot = np.full(refined.N_BOOT, np.nan)
    for bi in range(refined.N_BOOT):
        sampled = rng.integers(0, n_blocks, n_blocks)
        numerator = counts[sampled].sum(axis=0)
        denominator = covered[sampled].sum(axis=0)
        rates = numerator / denominator
        log_rr_boot[bi] = np.log(rates[anti_i] / rates[inter_i])
        anti_chunks = [signals[block][anti_i] for block in sampled if signals[block][anti_i].size]
        inter_chunks = [signals[block][inter_i] for block in sampled if signals[block][inter_i].size]
        if anti_chunks and inter_chunks:
            strength_boot[bi] = float(np.median(np.concatenate(anti_chunks)) - np.median(np.concatenate(inter_chunks)))

    log_lo, log_hi, occurrence_p, occurrence_n = refined.bootstrap_wald(observed_log_rr, log_rr_boot)
    strength_lo, strength_hi, strength_p, strength_n = refined.bootstrap_wald(
        observed_strength_diff, strength_boot
    )
    return {
        "species": species,
        "context": "antisense_gene_body",
        "reference": "intergenic_unannotated",
        "pause_rate_ratio": float(np.exp(observed_log_rr)),
        "pause_rate_ratio_ci_low": float(np.exp(log_lo)),
        "pause_rate_ratio_ci_high": float(np.exp(log_hi)),
        "occurrence_p_block_bootstrap_wald": occurrence_p,
        "occurrence_n_bootstrap_resamples": occurrence_n,
        "median_log2_strength_difference": observed_strength_diff,
        "median_log2_strength_difference_ci_low": strength_lo,
        "median_log2_strength_difference_ci_high": strength_hi,
        "strength_p_block_bootstrap_wald": strength_p,
        "strength_n_bootstrap_resamples": strength_n,
    }


def contrast_label(context, reference):
    return f"{LABELS[context]} vs\n{LABELS[reference]}"


def draw_strength_panel(ax, pauses, pairwise, species, panel):
    values = [
        pauses.loc[pauses["plot_context"] == context, "log2_summit_signal_plus1"].astype(float).to_numpy()
        for context in CONTEXTS
    ]
    box = ax.boxplot(
        values,
        positions=[1, 2, 3],
        widths=0.56,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "white", "linewidth": 1.7},
        whiskerprops={"color": COLORS[species], "linewidth": 1.1},
        capprops={"color": COLORS[species], "linewidth": 1.1},
        boxprops={"edgecolor": COLORS[species], "linewidth": 1.1},
    )
    for patch in box["boxes"]:
        patch.set_facecolor(COLORS[species])
        patch.set_alpha(0.80)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([LABELS[c] for c in CONTEXTS], rotation=24, ha="right")
    ax.set_ylabel("log2(shared-summit signal + 1)")
    ax.set_title(f"{panel}  {species} pause strength", fontweight="bold")
    all_values = np.concatenate(values)
    low, high = np.quantile(all_values, [0.01, 0.99])
    span = high - low
    ax.set_ylim(low - 0.08 * span, high + 0.58 * span)
    bracket_specs = [
        ("antisense_gene_body", "intergenic_unannotated", 2, 3),
        ("antisense_gene_body", "gene_body", 1, 2),
        ("intergenic_unannotated", "gene_body", 1, 3),
    ]
    for level, (context, reference, x1, x2) in enumerate(bracket_specs):
        row = pairwise.loc[
            (pairwise["species"] == species)
            & (pairwise["context"] == context)
            & (pairwise["reference"] == reference)
        ]
        if row.empty:
            raise RuntimeError(f"Missing strength contrast: {species}, {context}, {reference}")
        q = float(row.iloc[0]["strength_q_bh"])
        y = high + (0.08 + 0.14 * level) * span
        refined.add_bracket(ax, x1, x2, y, refined.q_text(q), 0.025 * span)
    ax.grid(axis="y", color="#D8DEDD", linewidth=0.7, alpha=0.75)
    ax.set_axisbelow(True)


def plot_allpairs(pairwise, pauses, output):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(15.5, 5.9), dpi=160, gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]}
    )
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.22, top=0.72, wspace=0.38)
    y = np.arange(len(CONTRASTS))
    offsets = {"E. coli": -0.10, "B. subtilis": 0.10}
    all_low = pairwise["pause_rate_ratio_ci_low"].to_numpy(float)
    all_high = pairwise["pause_rate_ratio_ci_high"].to_numpy(float)
    effect_span = max(float(np.nanmax(all_high) - np.nanmin(all_low)), 0.20)
    x_left = max(0.0, float(np.nanmin(all_low) - 0.08 * effect_span))
    text_x = float(np.nanmax(all_high) + 0.08 * effect_span)
    x_right = float(text_x + 0.78 * effect_span)
    for species in ["E. coli", "B. subtilis"]:
        sub = pairwise.loc[pairwise["species"] == species].set_index(["context", "reference"])
        rr = np.array([float(sub.loc[contrast, "pause_rate_ratio"]) for contrast in CONTRASTS])
        lo = np.array([float(sub.loc[contrast, "pause_rate_ratio_ci_low"]) for contrast in CONTRASTS])
        hi = np.array([float(sub.loc[contrast, "pause_rate_ratio_ci_high"]) for contrast in CONTRASTS])
        ypos = y + offsets[species]
        axes[0].errorbar(
            rr,
            ypos,
            xerr=np.vstack([rr - lo, hi - rr]),
            fmt="o",
            color=COLORS[species],
            ecolor=COLORS[species],
            elinewidth=1.5,
            capsize=3,
            markersize=6.5,
        )
        for xi, yi, contrast in zip(rr, ypos, CONTRASTS):
            q = float(sub.loc[contrast, "occurrence_q_bh"])
            axes[0].text(
                text_x,
                yi,
                f"{species}: RR={xi:.2f}; {refined.q_text(q)}",
                va="center",
                fontsize=7.5,
                color=COLORS[species],
            )
    axes[0].axvline(1.0, color="#6D7774", linestyle="--", linewidth=1.0)
    axes[0].set_xlim(x_left, x_right)
    axes[0].xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([contrast_label(*contrast) for contrast in CONTRASTS])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Pause occurrence rate ratio (95% CI)")
    axes[0].set_title("A  Occurrence effects", fontweight="bold")
    axes[0].grid(axis="x", color="#D8DEDD", linewidth=0.7, alpha=0.75)
    axes[0].set_axisbelow(True)

    for ax, species, panel in [(axes[1], "E. coli", "B"), (axes[2], "B. subtilis", "C")]:
        draw_strength_panel(ax, pauses.loc[pauses["species"] == species], pairwise, species, panel)
    fig.suptitle(
        "Antisense gene bodies show reduced pausing relative to sense and intergenic contexts",
        y=0.965,
        fontsize=16.5,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.865,
        "Whiskers and q values: 1,000 50-kb block bootstraps; two-sided Wald tests with BH correction across all pairwise contrasts.",
        ha="center",
        fontsize=9.0,
        color="#4D5A57",
    )
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    if OUTDIR.exists() or OUTDIR.is_symlink():
        raise RuntimeError(f"Refusing to overwrite existing output: {OUTDIR}")
    if WORKDIR.exists() or WORKDIR.is_symlink():
        raise RuntimeError(f"Refusing to reuse existing work directory: {WORKDIR}")
    WORKDIR.mkdir(parents=False)
    summary, old_pairwise, block_rows, pauses = refined.load_broad_results()
    missing = []
    for species in ["E. coli", "B. subtilis"]:
        missing.append(
            compute_missing_contrast(
                species,
                block_rows.loc[block_rows["species"] == species],
                pauses.loc[pauses["species"] == species],
            )
        )
    pairwise = pd.concat(
        [old_pairwise.drop(columns=["occurrence_q_bh", "strength_q_bh"]), pd.DataFrame(missing)],
        ignore_index=True,
    )
    pairwise = refined.apply_family_fdr(pairwise)
    if len(pairwise) != 6 or pairwise[["occurrence_q_bh", "strength_q_bh"]].isna().any().any():
        raise RuntimeError("All-pairwise statistics QC failed")
    summary.to_csv(WORKDIR / "broad_context_summary.tsv", sep="\t", index=False)
    pairwise.to_csv(WORKDIR / "broad_context_all_pairwise_stats.tsv", sep="\t", index=False)
    plot_allpairs(pairwise, pauses, WORKDIR / "broad_context_allpairs_pause_statistics_v1.png")
    definition = {
        "contexts": CONTEXTS,
        "contrasts": [{"numerator": a, "reference": b} for a, b in CONTRASTS],
        "occurrence": "formal evaluable shared summits per 1,000 covered strand-specific positions",
        "strength": "log2(shared-summit signal + 1) among formal pause sites",
        "effect_ci": "normal 95% CI from 1,000 chromosome 50-kb block-bootstrap standard errors",
        "p_value": "two-sided Wald test using the standard error of the same block-bootstrap estimator",
        "multiple_testing": "BH across all six species-by-contrast comparisons within each endpoint",
        "seed": refined.SEED,
    }
    (WORKDIR / "analysis_definition.json").write_text(json.dumps(definition, indent=2) + "\n")
    (WORKDIR / "ANALYSIS_COMPLETE.txt").write_text("PASS\n")
    WORKDIR.rename(OUTDIR)
    print(f"ANALYSIS_COMPLETE={OUTDIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if WORKDIR.exists() and not OUTDIR.exists():
            (WORKDIR / "ANALYSIS_FAILED.txt").write_text("FAIL\n")
        raise
