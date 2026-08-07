#!/usr/bin/env python3
"""Compare bacterial RNAP pausing across three strand-aware genomic contexts.

Primary occurrence metric:
    high-confidence shared-summit pauses per 1,000 strand-specific genomic
    positions with at least one observed RNA 3' end in any formal sample.

Secondary strength metric:
    median log2(shared-summit signal + 1) among high-confidence pauses.

Uncertainty is estimated with 1,000 chromosome 50-kb block bootstraps.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE = Path("/data/szhao_data/03_Bacterial")
OUTDIR = BASE / "results/gene_structure_pausing_three_context_v1"
WORKDIR = BASE / "results/gene_structure_pausing_three_context_v1.work"
BLOCK_BP = 50_000
N_BOOT = 1_000
BOOT_SEED = 42

CONTEXTS = ["gene_body", "antisense_gene_body", "intergenic_unannotated"]
CONTEXT_LABELS = {
    "gene_body": "Sense gene body",
    "antisense_gene_body": "Antisense gene body",
    "intergenic_unannotated": "Intergenic",
}
COLORS = {"E. coli": "#008C76", "B. subtilis": "#E36A5C"}

SPECIES = {
    "E. coli": {
        "chrom": "NC_000913.3",
        "chrom_len": 4_641_652,
        "gff": BASE / "ref/ecoli_MG1655_NC_000913.3.gff",
        "positive": BASE
        / "results/model_input/shared_summit_201bp_stratified_all_negative_v1"
        / "ecoli_shared_summit_positive201_all.tsv",
        "count_files": [
            BASE / "SRR1232430/SRR1232430.trimmed.RNAstrand.3end.paraclu_input.tsv",
            BASE / "SRR1603659/SRR1603659.trimmed.RNAstrand.3end.paraclu_input.tsv",
            BASE / "SRR24324338/SRR24324338.trimmed.RNAstrand.3end.paraclu_input.tsv",
            BASE / "SRR24324339/SRR24324339.trimmed.RNAstrand.3end.paraclu_input.tsv",
            BASE / "SRR24324340/SRR24324340.trimmed.RNAstrand.3end.paraclu_input.tsv",
        ],
    },
    "B. subtilis": {
        "chrom": "NC_000964.3",
        "chrom_len": 4_215_606,
        "gff": BASE / "species/bsubtilis/ref/bsubtilis_168_NC_000964.3.gff3",
        "positive": BASE
        / "species/bsubtilis/results/model_input"
        / "shared_summit_201bp_stratified_matched_negative_v1"
        / "bsubtilis_shared_summit_positive201_all_annotated.tsv",
        "count_files": [
            BASE
            / "species/bsubtilis/signals/rna3end_counts_mapq10_v1"
            / f"{sample}.rna3end.counts.tsv.gz"
            for sample in ["SRR1232437", "SRR10987372", "SRR10987373", "SRR10987374"]
        ],
    },
}


def open_text(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return math.nan, math.nan
    return tuple(np.percentile(finite, [2.5, 97.5]).tolist())


def build_gene_masks(gff: Path, chrom: str, chrom_len: int):
    masks = {"+": np.zeros(chrom_len + 1, dtype=np.bool_), "-": np.zeros(chrom_len + 1, dtype=np.bool_)}
    gene_counts = {"+": 0, "-": 0}
    with gff.open() as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9:
                continue
            seqid, _, feature, start, end, _, strand, _, _ = fields
            if seqid != chrom or feature != "gene" or strand not in masks:
                continue
            start1, end1 = int(start), int(end)
            if not (1 <= start1 <= end1 <= chrom_len):
                raise RuntimeError(f"Invalid gene coordinates in {gff}: {start1}-{end1}")
            masks[strand][start1 : end1 + 1] = True
            gene_counts[strand] += 1
    if not gene_counts["+"] or not gene_counts["-"]:
        raise RuntimeError(f"Empty strand-specific gene annotation: {gff}")
    return masks, gene_counts


def context_codes(masks):
    codes = {}
    for strand, opposite in [("+", "-"), ("-", "+")]:
        codes[strand] = np.where(masks[strand], 0, np.where(masks[opposite], 1, 2)).astype(np.uint8)
    return codes


def read_coverage_support(paths, chrom: str, chrom_len: int):
    support = {"+": np.zeros(chrom_len + 1, dtype=np.uint8), "-": np.zeros(chrom_len + 1, dtype=np.uint8)}
    file_qc = []
    for path in paths:
        rows = 0
        reads = 0
        invalid = 0
        adjacent_duplicates = 0
        previous = None
        with open_text(path) as handle:
            for line in handle:
                if not line.strip() or line.startswith("#"):
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 4:
                    invalid += 1
                    continue
                row_chrom, strand, pos_text, count_text = fields[:4]
                if row_chrom != chrom or strand not in support:
                    invalid += 1
                    continue
                pos = int(pos_text)
                count = int(float(count_text))
                if not (1 <= pos <= chrom_len) or count <= 0:
                    invalid += 1
                    continue
                key = (strand, pos)
                if key == previous:
                    adjacent_duplicates += 1
                else:
                    support[strand][pos] += 1
                previous = key
                rows += 1
                reads += count
        file_qc.append(
            {
                "file": str(path),
                "rows": rows,
                "total_counts": reads,
                "invalid_rows": invalid,
                "adjacent_duplicate_positions": adjacent_duplicates,
            }
        )
    return support, file_qc


def covered_counts_by_block(support, codes, chrom_len: int):
    n_blocks = math.ceil(chrom_len / BLOCK_BP)
    ge1 = np.zeros((n_blocks, len(CONTEXTS)), dtype=np.int64)
    ge2 = np.zeros_like(ge1)
    for strand in ["+", "-"]:
        for threshold, target in [(1, ge1), (2, ge2)]:
            positions = np.flatnonzero(support[strand] >= threshold)
            positions = positions[positions > 0]
            blocks = (positions - 1) // BLOCK_BP
            ctx = codes[strand][positions]
            flat = blocks * len(CONTEXTS) + ctx
            target += np.bincount(flat, minlength=n_blocks * len(CONTEXTS)).reshape(n_blocks, len(CONTEXTS))
    return ge1, ge2


def load_pauses(path: Path, species: str, chrom: str, chrom_len: int, codes, support):
    frame = pd.read_csv(path, sep="\t", low_memory=False)
    required = {"chrom", "strand", "shared_summit_1based", "shared_summit_signal", "genomic_context", "window_id"}
    missing = required.difference(frame.columns)
    if missing:
        raise RuntimeError(f"Missing positive columns in {path}: {sorted(missing)}")
    if frame["window_id"].duplicated().any():
        raise RuntimeError(f"Duplicate window_id in {path}")
    if set(frame["chrom"].astype(str)) != {chrom}:
        raise RuntimeError(f"Unexpected chromosome in {path}")
    if not set(frame["strand"].astype(str)).issubset({"+", "-"}):
        raise RuntimeError(f"Unexpected strand in {path}")

    positions = frame["shared_summit_1based"].astype(int).to_numpy()
    if np.any((positions < 1) | (positions > chrom_len)):
        raise RuntimeError(f"Out-of-range summit in {path}")
    recomputed = []
    exact_support = []
    for strand, pos in zip(frame["strand"].astype(str), positions):
        recomputed.append(CONTEXTS[int(codes[strand][pos])])
        exact_support.append(int(support[strand][pos]))
    frame["recomputed_context"] = recomputed
    frame["exact_position_sample_support"] = exact_support
    frame["context_matches_formal"] = frame["genomic_context"].astype(str) == frame["recomputed_context"]
    frame["species"] = species
    frame["block_id"] = (positions - 1) // BLOCK_BP
    frame["log2_summit_signal_plus1"] = np.log2(frame["shared_summit_signal"].astype(float) + 1.0)
    return frame


def bootstrap_species(species: str, pauses: pd.DataFrame, covered_ge1: np.ndarray, covered_ge2: np.ndarray):
    n_blocks = covered_ge1.shape[0]
    pause_counts = np.zeros((n_blocks, len(CONTEXTS)), dtype=np.int64)
    pause_counts_ge2 = np.zeros_like(pause_counts)
    signal_by_block = [[np.empty(0, dtype=float) for _ in CONTEXTS] for _ in range(n_blocks)]
    for block in range(n_blocks):
        sub_block = pauses.loc[pauses["block_id"] == block]
        for ci, context in enumerate(CONTEXTS):
            sub = sub_block.loc[sub_block["recomputed_context"] == context]
            pause_counts[block, ci] = len(sub)
            pause_counts_ge2[block, ci] = int((sub["exact_position_sample_support"] >= 2).sum())
            signal_by_block[block][ci] = sub["log2_summit_signal_plus1"].to_numpy(dtype=float)

    observed_rate = pause_counts.sum(axis=0) / covered_ge1.sum(axis=0) * 1_000.0
    observed_rate_ge2 = pause_counts_ge2.sum(axis=0) / covered_ge2.sum(axis=0) * 1_000.0
    observed_median = np.array(
        [
            float(pauses.loc[pauses["recomputed_context"] == context, "log2_summit_signal_plus1"].median())
            for context in CONTEXTS
        ]
    )

    rng = np.random.default_rng(BOOT_SEED)
    boot_rates = np.full((N_BOOT, len(CONTEXTS)), np.nan)
    boot_medians = np.full_like(boot_rates, np.nan)
    for bi in range(N_BOOT):
        sampled = rng.integers(0, n_blocks, size=n_blocks)
        numerator = pause_counts[sampled].sum(axis=0)
        denominator = covered_ge1[sampled].sum(axis=0)
        boot_rates[bi] = np.divide(
            numerator * 1_000.0,
            denominator,
            out=np.full(len(CONTEXTS), np.nan),
            where=denominator > 0,
        )
        for ci in range(len(CONTEXTS)):
            chunks = [signal_by_block[block][ci] for block in sampled if signal_by_block[block][ci].size]
            if chunks:
                boot_medians[bi, ci] = float(np.median(np.concatenate(chunks)))

    summary_rows = []
    for ci, context in enumerate(CONTEXTS):
        subset = pauses.loc[pauses["recomputed_context"] == context, "shared_summit_signal"].astype(float)
        rate_lo, rate_hi = percentile_interval(boot_rates[:, ci])
        med_lo, med_hi = percentile_interval(boot_medians[:, ci])
        summary_rows.append(
            {
                "species": species,
                "context": context,
                "context_label": CONTEXT_LABELS[context],
                "n_pause": int(pause_counts[:, ci].sum()),
                "n_pause_exact_position_ge2_samples": int(pause_counts_ge2[:, ci].sum()),
                "n_covered_positions_ge1_sample": int(covered_ge1[:, ci].sum()),
                "n_covered_positions_ge2_samples": int(covered_ge2[:, ci].sum()),
                "pause_rate_per_1000_covered_ge1": observed_rate[ci],
                "pause_rate_ci_low": rate_lo,
                "pause_rate_ci_high": rate_hi,
                "sensitivity_rate_per_1000_covered_ge2": observed_rate_ge2[ci],
                "median_shared_summit_signal": float(subset.median()),
                "q25_shared_summit_signal": float(subset.quantile(0.25)),
                "q75_shared_summit_signal": float(subset.quantile(0.75)),
                "median_log2_signal_plus1": observed_median[ci],
                "median_log2_signal_ci_low": med_lo,
                "median_log2_signal_ci_high": med_hi,
            }
        )

    pair_rows = []
    pairs = [(1, 0), (2, 0), (1, 2)]
    for numerator_i, denominator_i in pairs:
        rate_ratio_boot = boot_rates[:, numerator_i] / boot_rates[:, denominator_i]
        rr_lo, rr_hi = percentile_interval(rate_ratio_boot)
        strength_diff_boot = boot_medians[:, numerator_i] - boot_medians[:, denominator_i]
        sd_lo, sd_hi = percentile_interval(strength_diff_boot)
        pair_rows.append(
            {
                "species": species,
                "numerator_context": CONTEXTS[numerator_i],
                "denominator_context": CONTEXTS[denominator_i],
                "pause_rate_ratio": observed_rate[numerator_i] / observed_rate[denominator_i],
                "pause_rate_ratio_ci_low": rr_lo,
                "pause_rate_ratio_ci_high": rr_hi,
                "median_log2_strength_difference": observed_median[numerator_i] - observed_median[denominator_i],
                "median_log2_strength_difference_ci_low": sd_lo,
                "median_log2_strength_difference_ci_high": sd_hi,
            }
        )

    block_rows = []
    for block in range(n_blocks):
        for ci, context in enumerate(CONTEXTS):
            block_rows.append(
                {
                    "species": species,
                    "block_id": block,
                    "block_start_0based": block * BLOCK_BP,
                    "context": context,
                    "pause_count": int(pause_counts[block, ci]),
                    "pause_count_exact_position_ge2_samples": int(pause_counts_ge2[block, ci]),
                    "covered_positions_ge1_sample": int(covered_ge1[block, ci]),
                    "covered_positions_ge2_samples": int(covered_ge2[block, ci]),
                }
            )
    return summary_rows, pair_rows, block_rows


def plot_summary(summary: pd.DataFrame, output: Path):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 9,
            "ytick.labelsize": 10,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.3), dpi=160, constrained_layout=True)
    y = np.arange(len(CONTEXTS))
    offsets = {"E. coli": -0.10, "B. subtilis": 0.10}
    for species in SPECIES:
        sub = summary.loc[summary["species"] == species].set_index("context").loc[CONTEXTS]
        color = COLORS[species]
        ypos = y + offsets[species]
        rate = sub["pause_rate_per_1000_covered_ge1"].to_numpy(float)
        rate_lo = sub["pause_rate_ci_low"].to_numpy(float)
        rate_hi = sub["pause_rate_ci_high"].to_numpy(float)
        axes[0].errorbar(
            rate,
            ypos,
            xerr=np.vstack([rate - rate_lo, rate_hi - rate]),
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.4,
            capsize=3,
            markersize=6,
            label=species,
        )
        strength = sub["median_log2_signal_plus1"].to_numpy(float)
        strength_lo = sub["median_log2_signal_ci_low"].to_numpy(float)
        strength_hi = sub["median_log2_signal_ci_high"].to_numpy(float)
        axes[1].errorbar(
            strength,
            ypos,
            xerr=np.vstack([strength - strength_lo, strength_hi - strength]),
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.4,
            capsize=3,
            markersize=6,
        )
        for xi, yi, value in zip(rate, ypos, rate):
            axes[0].annotate(f"{value:.2f}", (xi, yi), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=color)
        for xi, yi, value in zip(strength, ypos, strength):
            axes[1].annotate(f"{value:.2f}", (xi, yi), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=color)

    labels = [CONTEXT_LABELS[c] for c in CONTEXTS]
    for ax in axes:
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.grid(axis="x", color="#D7DEDD", linewidth=0.8, alpha=0.8)
        ax.set_axisbelow(True)
    axes[0].set_title("A  Pause occurrence")
    axes[0].set_xlabel("Pauses per 1,000 covered strand-specific positions")
    axes[0].legend(frameon=False, loc="lower right")
    axes[1].set_title("B  Pause strength")
    axes[1].set_xlabel("Median log2(shared-summit signal + 1)")
    fig.suptitle("RNA polymerase pausing across genomic contexts", fontsize=17, fontweight="bold")
    fig.text(
        0.5,
        0.01,
        "Points: observed values; whiskers: 95% CI from 1,000 chromosome 50-kb block bootstraps.",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#4D5A57",
    )
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    if OUTDIR.exists() or OUTDIR.is_symlink():
        raise RuntimeError(f"Refusing to overwrite existing output: {OUTDIR}")
    if WORKDIR.exists() or WORKDIR.is_symlink():
        raise RuntimeError(f"Refusing to reuse work directory: {WORKDIR}")
    for config in SPECIES.values():
        for path in [config["gff"], config["positive"], *config["count_files"]]:
            if not Path(path).is_file():
                raise FileNotFoundError(path)

    WORKDIR.mkdir(parents=False)
    all_summaries = []
    all_pairs = []
    all_blocks = []
    all_file_qc = []
    all_pause_frames = []
    species_qc = []

    for species, config in SPECIES.items():
        masks, gene_counts = build_gene_masks(config["gff"], config["chrom"], config["chrom_len"])
        codes = context_codes(masks)
        support, file_qc = read_coverage_support(config["count_files"], config["chrom"], config["chrom_len"])
        for row in file_qc:
            row["species"] = species
        all_file_qc.extend(file_qc)
        covered_ge1, covered_ge2 = covered_counts_by_block(support, codes, config["chrom_len"])
        pauses = load_pauses(
            config["positive"], species, config["chrom"], config["chrom_len"], codes, support
        )
        all_pause_frames.append(pauses)
        summary_rows, pair_rows, block_rows = bootstrap_species(species, pauses, covered_ge1, covered_ge2)
        all_summaries.extend(summary_rows)
        all_pairs.extend(pair_rows)
        all_blocks.extend(block_rows)
        species_qc.append(
            {
                "species": species,
                "chrom": config["chrom"],
                "chrom_len": config["chrom_len"],
                "n_samples": len(config["count_files"]),
                "n_genes_plus": gene_counts["+"],
                "n_genes_minus": gene_counts["-"],
                "n_pause_rows": len(pauses),
                "n_unique_window_ids": pauses["window_id"].nunique(),
                "n_formal_context_mismatches": int((~pauses["context_matches_formal"]).sum()),
                "n_pause_exact_position_uncovered": int((pauses["exact_position_sample_support"] == 0).sum()),
                "n_count_invalid_rows": int(sum(row["invalid_rows"] for row in file_qc)),
                "n_count_adjacent_duplicate_positions": int(
                    sum(row["adjacent_duplicate_positions"] for row in file_qc)
                ),
            }
        )

    summary = pd.DataFrame(all_summaries)
    pairwise = pd.DataFrame(all_pairs)
    block_summary = pd.DataFrame(all_blocks)
    count_qc = pd.DataFrame(all_file_qc)
    pause_annotated = pd.concat(all_pause_frames, ignore_index=True)
    qc = pd.DataFrame(species_qc)

    if int(qc["n_formal_context_mismatches"].sum()) != 0:
        raise RuntimeError("Recomputed context does not match formal context annotation")
    if int(qc["n_pause_exact_position_uncovered"].sum()) != 0:
        raise RuntimeError("At least one formal pause summit lacks RNA 3' end coverage")
    if int(qc["n_count_invalid_rows"].sum()) != 0:
        raise RuntimeError("Invalid RNA 3' end count rows detected")
    if int(qc["n_count_adjacent_duplicate_positions"].sum()) != 0:
        raise RuntimeError("Duplicate positions detected within a sample count file")

    summary.to_csv(WORKDIR / "context_summary.tsv", sep="\t", index=False)
    pairwise.to_csv(WORKDIR / "pairwise_context_effects.tsv", sep="\t", index=False)
    block_summary.to_csv(WORKDIR / "block50kb_context_counts.tsv", sep="\t", index=False)
    count_qc.to_csv(WORKDIR / "rna3end_count_file_qc.tsv", sep="\t", index=False)
    qc.to_csv(WORKDIR / "analysis_qc.tsv", sep="\t", index=False)
    pause_annotated.to_csv(
        WORKDIR / "formal_pause_sites_context_audit.tsv.gz", sep="\t", index=False, compression="gzip"
    )
    plot_summary(summary, WORKDIR / "gene_structure_pausing_three_context_v1.png")

    definition = {
        "analysis": "three strand-aware genomic contexts",
        "contexts": CONTEXTS,
        "primary_density": "high-confidence shared-summit pauses per 1,000 strand-specific positions with RNA 3' end count > 0 in at least one formal sample",
        "secondary_strength": "median log2(shared-summit signal + 1) among formal pauses",
        "uncertainty": f"{N_BOOT} chromosome {BLOCK_BP // 1000}-kb block bootstrap resamples",
        "bootstrap_seed": BOOT_SEED,
        "positive_sets": {species: str(config["positive"]) for species, config in SPECIES.items()},
        "gff_files": {species: str(config["gff"]) for species, config in SPECIES.items()},
        "warning": "Raw cross-species signal levels are descriptive because library depth and sample count differ; primary inference is within species.",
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
            failure = WORKDIR / "ANALYSIS_FAILED.txt"
            failure.write_text("FAIL\n")
        raise
