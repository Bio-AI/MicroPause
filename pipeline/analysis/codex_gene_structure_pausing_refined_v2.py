#!/usr/bin/env python3
"""Refined bacterial pausing analysis for broad contexts and CDS segments.

Outputs
-------
1. Broad-context statistics figure:
   - occurrence rate-ratio forest plot
   - site-level strength boxplots with block-aware significance labels
2. CDS segment statistics figure:
   - start-proximal (first 100 nt), internal CDS, stop-proximal (last 100 nt)
   - intergenic comparison; internal CDS is the reference
3. Translation-start and stop-codon aligned pause-rate profiles.

Inference uses chromosome 50-kb blocks. Effect-size uncertainty is estimated
with 1,000 block bootstraps. Two-sided Wald P values use the bootstrap standard
error of the same genome-wide effect estimator and are BH-adjusted within each
endpoint and analysis family.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

import codex_gene_structure_pausing_three_context_v1 as base


OUTDIR = base.BASE / "results/gene_structure_pausing_refined_v2"
WORKDIR = base.BASE / "results/gene_structure_pausing_refined_v2.work"
BROAD_DIR = base.BASE / "results/gene_structure_pausing_three_context_v2"

BLOCK_BP = 50_000
N_BOOT = 1_000
SEED = 42
Z_975 = 1.959963984540054
MIN_CDS_BP = 300
EDGE_BP = 100

BROAD_CONTEXTS = ["gene_body", "antisense_gene_body", "intergenic_unannotated"]
BROAD_LABELS = {
    "gene_body": "Sense gene body",
    "antisense_gene_body": "Antisense gene body",
    "intergenic_unannotated": "Intergenic",
}
SEGMENTS = ["start_proximal", "internal_cds", "stop_proximal", "intergenic_unannotated"]
SEGMENT_LABELS = {
    "start_proximal": "CDS first 100 nt",
    "internal_cds": "Internal CDS",
    "stop_proximal": "CDS last 100 nt",
    "intergenic_unannotated": "Intergenic",
}
COLORS = {"E. coli": "#008C76", "B. subtilis": "#E36A5C"}


def bh_adjust(p_values):
    values = np.asarray(p_values, dtype=float)
    out = np.full(values.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    if not valid.size:
        return out
    order = valid[np.argsort(values[valid])]
    m = len(order)
    adjusted = np.empty(m, dtype=float)
    running = 1.0
    for reverse_rank, idx in enumerate(order[::-1], 1):
        rank = m - reverse_rank + 1
        running = min(running, values[idx] * m / rank)
        adjusted[m - reverse_rank] = running
    out[order] = np.clip(adjusted, 0, 1)
    return out


def bootstrap_wald(estimate, bootstrap_estimates):
    values = np.asarray(bootstrap_estimates, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 100:
        return math.nan, math.nan, math.nan, int(values.size)
    standard_error = float(values.std(ddof=1))
    if not np.isfinite(standard_error) or standard_error <= 0:
        return math.nan, math.nan, math.nan, int(values.size)
    low = float(estimate - Z_975 * standard_error)
    high = float(estimate + Z_975 * standard_error)
    p_value = float(math.erfc(abs(float(estimate)) / standard_error / math.sqrt(2.0)))
    return low, high, p_value, int(values.size)


def percentile_ci(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return math.nan, math.nan
    return tuple(np.percentile(values, [2.5, 97.5]).tolist())


def read_cds(gff, chrom, chrom_len):
    cds = []
    seen = set()
    with Path(gff).open() as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9:
                continue
            seqid, _, feature, start, end, _, strand, _, attrs = fields
            if seqid != chrom or feature != "CDS" or strand not in {"+", "-"}:
                continue
            start1, end1 = int(start), int(end)
            length = end1 - start1 + 1
            if not (1 <= start1 <= end1 <= chrom_len):
                raise RuntimeError(f"Invalid CDS coordinates: {start1}-{end1}")
            key = (start1, end1, strand)
            if key in seen:
                continue
            seen.add(key)
            cds.append(
                {
                    "start": start1,
                    "end": end1,
                    "strand": strand,
                    "length": length,
                    "eligible": length >= MIN_CDS_BP,
                    "attrs": attrs,
                }
            )
    if not cds:
        raise RuntimeError(f"No CDS features in {gff}")
    return cds


def assign_slice(array, start1, end1, code):
    view = array[start1 : end1 + 1]
    empty = view == 255
    conflict = (~empty) & (view != code)
    view[empty] = code
    view[conflict] = 254


def build_segment_codes(cds, gene_masks, chrom_len):
    codes = {"+": np.full(chrom_len + 1, 255, dtype=np.uint8), "-": np.full(chrom_len + 1, 255, dtype=np.uint8)}
    eligible = [row for row in cds if row["eligible"]]
    for row in eligible:
        start, end, strand = row["start"], row["end"], row["strand"]
        if strand == "+":
            intervals = [
                (start, start + EDGE_BP - 1, 0),
                (start + EDGE_BP, end - EDGE_BP, 1),
                (end - EDGE_BP + 1, end, 2),
            ]
        else:
            intervals = [
                (end - EDGE_BP + 1, end, 0),
                (start + EDGE_BP, end - EDGE_BP, 1),
                (start, start + EDGE_BP - 1, 2),
            ]
        for lo, hi, code in intervals:
            if hi >= lo:
                assign_slice(codes[strand], lo, hi, code)

    intergenic = ~(gene_masks["+"] | gene_masks["-"])
    for strand in ["+", "-"]:
        codes[strand][intergenic] = 3
    return codes, eligible


def covered_by_block(support, codes, chrom_len, n_contexts):
    n_blocks = math.ceil(chrom_len / BLOCK_BP)
    covered = np.zeros((n_blocks, n_contexts), dtype=np.int64)
    for strand in ["+", "-"]:
        positions = np.flatnonzero(support[strand] >= 1)
        positions = positions[positions > 0]
        code = codes[strand][positions]
        keep = code < n_contexts
        positions, code = positions[keep], code[keep]
        blocks = (positions - 1) // BLOCK_BP
        flat = blocks * n_contexts + code
        covered += np.bincount(flat, minlength=n_blocks * n_contexts).reshape(n_blocks, n_contexts)
    return covered


def annotate_segments(pauses, codes):
    labels = []
    raw_codes = []
    for strand, pos in zip(pauses["strand"].astype(str), pauses["shared_summit_1based"].astype(int)):
        code = int(codes[strand][pos])
        raw_codes.append(code)
        labels.append(SEGMENTS[code] if code < len(SEGMENTS) else "excluded_other_or_ambiguous")
    result = pauses.copy()
    result["cds_segment_code"] = raw_codes
    result["cds_segment"] = labels
    return result


def metric_tables(species, contexts, labels, covered, pauses, context_column, reference, comparisons):
    n_blocks = covered.shape[0]
    n_contexts = len(contexts)
    counts = np.zeros((n_blocks, n_contexts), dtype=np.int64)
    signals = [[np.empty(0, dtype=float) for _ in contexts] for _ in range(n_blocks)]
    raw_signals = []
    for ci, context in enumerate(contexts):
        subset = pauses.loc[pauses[context_column] == context]
        raw_signals.append(subset["shared_summit_signal"].astype(float).to_numpy())
        for block, block_subset in subset.groupby("block_id"):
            block = int(block)
            if 0 <= block < n_blocks:
                counts[block, ci] = len(block_subset)
                signals[block][ci] = block_subset["log2_summit_signal_plus1"].astype(float).to_numpy()

    observed_rates = counts.sum(axis=0) / covered.sum(axis=0) * 1_000.0
    observed_medians = np.array([float(np.median(values)) if len(values) else math.nan for values in raw_signals])
    observed_log_medians = np.array(
        [
            float(pauses.loc[pauses[context_column] == context, "log2_summit_signal_plus1"].median())
            for context in contexts
        ]
    )

    rng = np.random.default_rng(SEED)
    boot_rates = np.full((N_BOOT, n_contexts), np.nan)
    boot_medians = np.full((N_BOOT, n_contexts), np.nan)
    for bi in range(N_BOOT):
        sampled = rng.integers(0, n_blocks, n_blocks)
        numerator = counts[sampled].sum(axis=0)
        denominator = covered[sampled].sum(axis=0)
        boot_rates[bi] = np.divide(
            numerator * 1_000.0,
            denominator,
            out=np.full(n_contexts, np.nan),
            where=denominator > 0,
        )
        for ci in range(n_contexts):
            chunks = [signals[block][ci] for block in sampled if signals[block][ci].size]
            if chunks:
                boot_medians[bi, ci] = float(np.median(np.concatenate(chunks)))

    summary = []
    for ci, context in enumerate(contexts):
        rate_lo, rate_hi = percentile_ci(boot_rates[:, ci])
        med_lo, med_hi = percentile_ci(boot_medians[:, ci])
        values = raw_signals[ci]
        summary.append(
            {
                "species": species,
                "context": context,
                "label": labels[context],
                "n_pause": int(counts[:, ci].sum()),
                "n_covered_positions": int(covered[:, ci].sum()),
                "pause_rate_per_1000_covered": observed_rates[ci],
                "pause_rate_ci_low": rate_lo,
                "pause_rate_ci_high": rate_hi,
                "median_shared_summit_signal": observed_medians[ci],
                "median_log2_signal_plus1": observed_log_medians[ci],
                "median_log2_signal_ci_low": med_lo,
                "median_log2_signal_ci_high": med_hi,
                "q25_log2_signal_plus1": float(np.quantile(np.log2(values + 1), 0.25)) if len(values) else math.nan,
                "q75_log2_signal_plus1": float(np.quantile(np.log2(values + 1), 0.75)) if len(values) else math.nan,
            }
        )

    context_index = {context: i for i, context in enumerate(contexts)}
    ref_i = context_index[reference]
    pairwise = []
    for context in comparisons:
        ci = context_index[context]
        observed_log_rr = float(np.log(observed_rates[ci] / observed_rates[ref_i]))
        log_rr_boot = np.log(boot_rates[:, ci] / boot_rates[:, ref_i])
        log_rr_lo, log_rr_hi, p_occ, n_occ_boot = bootstrap_wald(observed_log_rr, log_rr_boot)
        rr_lo, rr_hi = float(np.exp(log_rr_lo)), float(np.exp(log_rr_hi))
        observed_strength_diff = float(observed_log_medians[ci] - observed_log_medians[ref_i])
        strength_boot = boot_medians[:, ci] - boot_medians[:, ref_i]
        sd_lo, sd_hi, p_strength, n_strength_boot = bootstrap_wald(
            observed_strength_diff, strength_boot
        )
        pairwise.append(
            {
                "species": species,
                "context": context,
                "reference": reference,
                "pause_rate_ratio": observed_rates[ci] / observed_rates[ref_i],
                "pause_rate_ratio_ci_low": rr_lo,
                "pause_rate_ratio_ci_high": rr_hi,
                "occurrence_p_block_bootstrap_wald": p_occ,
                "occurrence_n_bootstrap_resamples": n_occ_boot,
                "median_log2_strength_difference": observed_strength_diff,
                "median_log2_strength_difference_ci_low": sd_lo,
                "median_log2_strength_difference_ci_high": sd_hi,
                "strength_p_block_bootstrap_wald": p_strength,
                "strength_n_bootstrap_resamples": n_strength_boot,
            }
        )
    block_rows = []
    for block in range(n_blocks):
        for ci, context in enumerate(contexts):
            block_rows.append(
                {
                    "species": species,
                    "block_id": block,
                    "context": context,
                    "pause_count": int(counts[block, ci]),
                    "covered_positions": int(covered[block, ci]),
                }
            )
    return pd.DataFrame(summary), pd.DataFrame(pairwise), pd.DataFrame(block_rows)


def apply_family_fdr(pairwise):
    frame = pairwise.copy()
    frame["occurrence_q_bh"] = bh_adjust(frame["occurrence_p_block_bootstrap_wald"].to_numpy())
    frame["strength_q_bh"] = bh_adjust(frame["strength_p_block_bootstrap_wald"].to_numpy())
    return frame


def q_text(q):
    if not np.isfinite(q):
        return "q=NA"
    if q < 0.001:
        return "q<0.001"
    if q >= 0.05:
        return f"q={q:.2f} (ns)"
    return f"q={q:.3f}"


def add_bracket(ax, x1, x2, y, text, height):
    ax.plot([x1, x1, x2, x2], [y, y + height, y + height, y], color="#303735", lw=1.0, clip_on=False)
    ax.text((x1 + x2) / 2, y + height * 1.25, text, ha="center", va="bottom", fontsize=8.2)


def draw_strength_box(ax, pauses, context_column, contexts, labels, species, pairwise, reference):
    values = [
        pauses.loc[pauses[context_column] == context, "log2_summit_signal_plus1"].astype(float).to_numpy()
        for context in contexts
    ]
    box = ax.boxplot(
        values,
        positions=np.arange(1, len(contexts) + 1),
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
    ax.set_xticks(np.arange(1, len(contexts) + 1))
    ax.set_xticklabels([labels[c] for c in contexts], rotation=24, ha="right")
    ax.set_ylabel("log2(shared-summit signal + 1)")
    ax.set_title(species, fontstyle="italic", fontweight="bold")
    all_values = np.concatenate([v for v in values if len(v)])
    low, high = np.quantile(all_values, [0.01, 0.99])
    span = high - low
    ax.set_ylim(low - 0.08 * span, high + 0.45 * span)
    ref_pos = contexts.index(reference) + 1
    compared_contexts = [context for context in contexts if context != reference]
    for idx, context in enumerate(compared_contexts, 1):
        row = pairwise.loc[(pairwise["species"] == species) & (pairwise["context"] == context)]
        if row.empty:
            continue
        q = float(row.iloc[0]["strength_q_bh"])
        y = high + (0.10 + 0.13 * (idx - 1)) * span
        context_pos = contexts.index(context) + 1
        add_bracket(ax, ref_pos, context_pos, y, q_text(q), 0.025 * span)
    ax.grid(axis="y", color="#D8DEDD", linewidth=0.7, alpha=0.75)
    ax.set_axisbelow(True)


def plot_effect_figure(summary, pairwise, pauses, contexts, labels, reference, title, output):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(15.2, 5.7), dpi=160, gridspec_kw={"width_ratios": [1.28, 1.0, 1.0]}
    )
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.22, top=0.73, wspace=0.36)
    comparisons = [c for c in contexts if c != reference]
    y = np.arange(len(comparisons))
    offsets = {"E. coli": -0.10, "B. subtilis": 0.10}
    all_low = pairwise["pause_rate_ratio_ci_low"].to_numpy(float)
    all_high = pairwise["pause_rate_ratio_ci_high"].to_numpy(float)
    effect_span = max(float(np.nanmax(all_high) - np.nanmin(all_low)), 0.20)
    x_left = max(0.0, float(np.nanmin(all_low) - 0.08 * effect_span))
    text_x = float(np.nanmax(all_high) + 0.08 * effect_span)
    x_right = float(text_x + 0.72 * effect_span)
    for species in ["E. coli", "B. subtilis"]:
        sub = pairwise.loc[pairwise["species"] == species].set_index("context").loc[comparisons]
        rr = sub["pause_rate_ratio"].to_numpy(float)
        lo = sub["pause_rate_ratio_ci_low"].to_numpy(float)
        hi = sub["pause_rate_ratio_ci_high"].to_numpy(float)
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
            label=species,
        )
        for xi, yi, context in zip(rr, ypos, comparisons):
            q = float(sub.loc[context, "occurrence_q_bh"])
            axes[0].text(
                text_x,
                yi,
                f"{species}: RR={xi:.2f}; {q_text(q)}",
                va="center",
                fontsize=7.6,
                color=COLORS[species],
            )
    axes[0].axvline(1.0, color="#6D7774", linestyle="--", linewidth=1.0)
    axes[0].set_xlim(x_left, x_right)
    axes[0].xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{labels[c]} vs\n{labels[reference]}" for c in comparisons])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Pause occurrence rate ratio (95% CI)")
    axes[0].set_title("A  Occurrence effects", fontweight="bold")
    axes[0].grid(axis="x", color="#D8DEDD", linewidth=0.7, alpha=0.75)
    axes[0].set_axisbelow(True)

    for ax, species, panel in [(axes[1], "E. coli", "B"), (axes[2], "B. subtilis", "C")]:
        draw_strength_box(
            ax,
            pauses.loc[pauses["species"] == species],
            "plot_context",
            contexts,
            labels,
            species,
            pairwise,
            reference,
        )
        ax.set_title(f"{panel}  {species} pause strength", fontweight="bold", fontstyle="normal")
    fig.suptitle(title, y=0.965, fontsize=17, fontweight="bold")
    fig.text(
        0.5,
        0.875,
        "Whiskers and q values: 50-kb block-bootstrap standard errors; two-sided Wald tests with BH correction.",
        ha="center",
        fontsize=9.1,
        color="#4D5A57",
    )
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def profile_counts(cds, support, pauses, chrom_len, anchor_kind, rel_start, rel_end, bin_bp=10):
    n_blocks = math.ceil(chrom_len / BLOCK_BP)
    n_bins = math.ceil((rel_end - rel_start) / bin_bp)
    numerator = np.zeros((n_blocks, n_bins), dtype=np.int64)
    denominator = np.zeros_like(numerator)
    pause_arrays = {"+": np.zeros(chrom_len + 1, dtype=np.int16), "-": np.zeros(chrom_len + 1, dtype=np.int16)}
    for strand, pos in zip(pauses["strand"].astype(str), pauses["shared_summit_1based"].astype(int)):
        pause_arrays[strand][pos] += 1
    rels = np.arange(rel_start, rel_end, dtype=int)
    bin_index = (rels - rel_start) // bin_bp
    for row in cds:
        strand = row["strand"]
        if anchor_kind == "start":
            anchor = row["start"] if strand == "+" else row["end"]
        else:
            anchor = row["end"] if strand == "+" else row["start"]
        positions = anchor + rels if strand == "+" else anchor - rels
        valid = (positions >= 1) & (positions <= chrom_len)
        positions_valid = positions[valid]
        bins_valid = bin_index[valid]
        block = (anchor - 1) // BLOCK_BP
        np.add.at(denominator[block], bins_valid, (support[strand][positions_valid] >= 1).astype(np.int64))
        np.add.at(numerator[block], bins_valid, pause_arrays[strand][positions_valid].astype(np.int64))
    centers = rel_start + (np.arange(n_bins) + 0.5) * bin_bp
    rate = numerator.sum(axis=0) / denominator.sum(axis=0) * 1_000.0
    rng = np.random.default_rng(SEED)
    boot = np.full((N_BOOT, n_bins), np.nan)
    for bi in range(N_BOOT):
        sampled = rng.integers(0, n_blocks, n_blocks)
        num = numerator[sampled].sum(axis=0)
        den = denominator[sampled].sum(axis=0)
        boot[bi] = np.divide(num * 1_000.0, den, out=np.full(n_bins, np.nan), where=den > 0)
    lo = np.nanpercentile(boot, 2.5, axis=0)
    hi = np.nanpercentile(boot, 97.5, axis=0)
    return pd.DataFrame(
        {
            "relative_position_bin_center": centers,
            "pause_rate_per_1000_covered": rate,
            "ci_low": lo,
            "ci_high": hi,
            "pause_count": numerator.sum(axis=0),
            "covered_positions": denominator.sum(axis=0),
        }
    )


def plot_profiles(profile, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0), dpi=160)
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.18, top=0.74, wspace=0.30)
    for ax, landmark, panel in [(axes[0], "translation_start", "A"), (axes[1], "stop_codon", "B")]:
        for species in ["E. coli", "B. subtilis"]:
            sub = profile.loc[(profile["species"] == species) & (profile["landmark"] == landmark)].sort_values(
                "relative_position_bin_center"
            )
            x = sub["relative_position_bin_center"].to_numpy(float)
            y = sub["pause_rate_per_1000_covered"].to_numpy(float)
            lo = sub["ci_low"].to_numpy(float)
            hi = sub["ci_high"].to_numpy(float)
            ax.plot(x, y, color=COLORS[species], linewidth=1.8, label=species)
            ax.fill_between(x, lo, hi, color=COLORS[species], alpha=0.16, linewidth=0)
        ax.axvline(0, color="#5D6764", linestyle="--", linewidth=1.0)
        ax.grid(axis="y", color="#D8DEDD", linewidth=0.7, alpha=0.75)
        ax.set_axisbelow(True)
        ax.set_xlabel("Position relative to landmark (nt)")
        ax.set_ylabel("Pauses per 1,000 covered positions")
        title = "Translation start" if landmark == "translation_start" else "Stop codon"
        ax.set_title(f"{panel}  {title}", fontweight="bold")
    axes[0].legend(frameon=False)
    fig.suptitle("Pause occurrence around translation landmarks", y=0.96, fontsize=17, fontweight="bold")
    fig.text(
        0.5,
        0.855,
        "Rates are shown in 10-nt bins; shaded regions are 95% CIs from 1,000 anchor-block bootstraps.",
        ha="center",
        fontsize=9.2,
        color="#4D5A57",
    )
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_broad_results():
    required = [
        BROAD_DIR / "context_summary.tsv",
        BROAD_DIR / "block50kb_context_counts.tsv",
        BROAD_DIR / "formal_pause_sites_context_audit.tsv.gz",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    block = pd.read_csv(required[1], sep="\t")
    pauses = pd.read_csv(required[2], sep="\t", low_memory=False)
    included = pauses["included_in_primary_analysis"]
    if included.dtype != bool:
        included = included.astype(str).str.lower().eq("true")
    pauses = pauses.loc[included].copy()
    pauses["plot_context"] = pauses["recomputed_context"]
    summaries = []
    pairs = []
    blocks = []
    for species in ["E. coli", "B. subtilis"]:
        sub_block = block.loc[block["species"] == species]
        n_blocks = int(sub_block["block_id"].max()) + 1
        covered = np.zeros((n_blocks, len(BROAD_CONTEXTS)), dtype=np.int64)
        for ci, context in enumerate(BROAD_CONTEXTS):
            current = sub_block.loc[sub_block["context"] == context].set_index("block_id")
            covered[current.index.astype(int), ci] = current["covered_positions_ge1_sample"].astype(int)
        summary, pair, block_out = metric_tables(
            species,
            BROAD_CONTEXTS,
            BROAD_LABELS,
            covered,
            pauses.loc[pauses["species"] == species],
            "recomputed_context",
            "gene_body",
            ["antisense_gene_body", "intergenic_unannotated"],
        )
        summaries.append(summary)
        pairs.append(pair)
        blocks.append(block_out)
    return pd.concat(summaries), apply_family_fdr(pd.concat(pairs, ignore_index=True)), pd.concat(blocks), pauses


def main():
    if OUTDIR.exists() or OUTDIR.is_symlink():
        raise RuntimeError(f"Refusing to overwrite existing output: {OUTDIR}")
    if WORKDIR.exists() or WORKDIR.is_symlink():
        raise RuntimeError(f"Refusing to reuse existing work directory: {WORKDIR}")
    WORKDIR.mkdir(parents=False)

    broad_summary, broad_pairwise, broad_blocks, broad_pauses = load_broad_results()
    broad_summary.to_csv(WORKDIR / "broad_context_summary.tsv", sep="\t", index=False)
    broad_pairwise.to_csv(WORKDIR / "broad_context_pairwise_stats.tsv", sep="\t", index=False)
    broad_blocks.to_csv(WORKDIR / "broad_context_block50kb.tsv", sep="\t", index=False)
    plot_effect_figure(
        broad_summary,
        broad_pairwise,
        broad_pauses,
        BROAD_CONTEXTS,
        BROAD_LABELS,
        "gene_body",
        "Antisense gene bodies show reduced RNA polymerase pausing",
        WORKDIR / "broad_context_pausing_statistics_v2.png",
    )

    segment_summaries = []
    segment_pairs = []
    segment_blocks = []
    segment_pause_frames = []
    profile_frames = []
    qc_rows = []

    for species, config in base.SPECIES.items():
        gene_masks, gene_counts = base.build_gene_masks(config["gff"], config["chrom"], config["chrom_len"])
        broad_codes = base.context_codes(gene_masks)
        support, count_qc = base.read_coverage_support(config["count_files"], config["chrom"], config["chrom_len"])
        if sum(row["invalid_rows"] + row["adjacent_duplicate_positions"] for row in count_qc):
            raise RuntimeError(f"Count QC failure for {species}")
        pauses = base.load_pauses(
            config["positive"], species, config["chrom"], config["chrom_len"], broad_codes, support
        )
        pauses = pauses.loc[pauses["exact_position_sample_support"] >= 1].copy()
        cds_all = read_cds(config["gff"], config["chrom"], config["chrom_len"])
        segment_codes, cds_eligible = build_segment_codes(cds_all, gene_masks, config["chrom_len"])
        covered = covered_by_block(support, segment_codes, config["chrom_len"], len(SEGMENTS))
        annotated = annotate_segments(pauses, segment_codes)
        annotated["plot_context"] = annotated["cds_segment"]
        included = annotated.loc[annotated["cds_segment"].isin(SEGMENTS)].copy()
        summary, pair, block_out = metric_tables(
            species,
            SEGMENTS,
            SEGMENT_LABELS,
            covered,
            included,
            "cds_segment",
            "internal_cds",
            ["start_proximal", "stop_proximal", "intergenic_unannotated"],
        )
        segment_summaries.append(summary)
        segment_pairs.append(pair)
        segment_blocks.append(block_out)
        segment_pause_frames.append(annotated)

        start_profile = profile_counts(
            cds_eligible, support, pauses, config["chrom_len"], "start", -200, 300
        )
        start_profile["species"] = species
        start_profile["landmark"] = "translation_start"
        stop_profile = profile_counts(
            cds_eligible, support, pauses, config["chrom_len"], "stop", -300, 200
        )
        stop_profile["species"] = species
        stop_profile["landmark"] = "stop_codon"
        profile_frames.extend([start_profile, stop_profile])

        qc_rows.append(
            {
                "species": species,
                "n_all_cds": len(cds_all),
                "n_cds_length_ge300": len(cds_eligible),
                "n_gene_plus": gene_counts["+"],
                "n_gene_minus": gene_counts["-"],
                "n_evaluable_formal_pauses": len(pauses),
                "n_pauses_in_segment_analysis": len(included),
                "n_pauses_excluded_other_or_ambiguous": int(
                    (annotated["cds_segment"] == "excluded_other_or_ambiguous").sum()
                ),
                "n_ambiguous_covered_positions": int(
                    sum(((segment_codes[strand] == 254) & (support[strand] >= 1)).sum() for strand in ["+", "-"])
                ),
                "n_context_mismatches": int((~pauses["context_matches_formal"]).sum()),
            }
        )

    segment_summary = pd.concat(segment_summaries, ignore_index=True)
    segment_pairwise = apply_family_fdr(pd.concat(segment_pairs, ignore_index=True))
    segment_blocks_df = pd.concat(segment_blocks, ignore_index=True)
    segment_pauses = pd.concat(segment_pause_frames, ignore_index=True)
    profiles = pd.concat(profile_frames, ignore_index=True)
    qc = pd.DataFrame(qc_rows)
    if int(qc["n_context_mismatches"].sum()) != 0:
        raise RuntimeError("Formal context mismatch in CDS analysis")

    segment_summary.to_csv(WORKDIR / "cds_segment_summary.tsv", sep="\t", index=False)
    segment_pairwise.to_csv(WORKDIR / "cds_segment_pairwise_stats.tsv", sep="\t", index=False)
    segment_blocks_df.to_csv(WORKDIR / "cds_segment_block50kb.tsv", sep="\t", index=False)
    segment_pauses.to_csv(
        WORKDIR / "formal_pauses_cds_segment_audit.tsv.gz", sep="\t", index=False, compression="gzip"
    )
    profiles.to_csv(WORKDIR / "translation_landmark_profiles.tsv", sep="\t", index=False)
    qc.to_csv(WORKDIR / "analysis_qc.tsv", sep="\t", index=False)

    plot_effect_figure(
        segment_summary,
        segment_pairwise,
        segment_pauses.loc[segment_pauses["cds_segment"].isin(SEGMENTS)].copy(),
        SEGMENTS,
        SEGMENT_LABELS,
        "internal_cds",
        "Pausing differs across coding-sequence regions",
        WORKDIR / "cds_segment_pausing_statistics_v2.png",
    )
    plot_profiles(profiles, WORKDIR / "translation_landmark_pause_profiles_v2.png")

    definition = {
        "broad_context_reference": "sense gene body",
        "cds_population": f"RefSeq protein-coding CDS-like CDS features with length >= {MIN_CDS_BP} nt",
        "cds_segments": {
            "start_proximal": f"first {EDGE_BP} nt in translation direction",
            "internal_cds": f"CDS excluding first and last {EDGE_BP} nt",
            "stop_proximal": f"last {EDGE_BP} nt in translation direction",
        },
        "cds_reference": "internal CDS",
        "occurrence": "formal evaluable shared summits per 1,000 covered strand-specific positions",
        "strength": "log2(shared-summit signal + 1)",
        "effect_ci": f"normal 95% CI from {N_BOOT} chromosome 50-kb block-bootstrap standard errors",
        "p_value": "two-sided Wald test using the standard error of the same block-bootstrap effect estimator",
        "multiple_testing": "Benjamini-Hochberg within endpoint and analysis family",
        "landmarks": {
            "translation_start": "-200 to +300 nt in 10-nt bins",
            "stop_codon": "-300 to +200 nt in 10-nt bins",
        },
        "not_in_scope": ["TSS", "5-prime UTR", "3-prime UTR", "TTS", "operon"],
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
