#!/usr/bin/env python3
"""Versioned three-context pausing analysis with explicit evaluability QC.

Formal shared summits with zero exact-position RNA 3' end coverage are retained
in the audit table but excluded from covered-position density and signal-strength
comparisons because neither endpoint is defined for those rows.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import codex_gene_structure_pausing_three_context_v1 as v1


OUTDIR = v1.BASE / "results/gene_structure_pausing_three_context_v2"
WORKDIR = v1.BASE / "results/gene_structure_pausing_three_context_v2.work"


def main():
    if OUTDIR.exists() or OUTDIR.is_symlink():
        raise RuntimeError(f"Refusing to overwrite existing output: {OUTDIR}")
    if WORKDIR.exists() or WORKDIR.is_symlink():
        raise RuntimeError(f"Refusing to reuse work directory: {WORKDIR}")
    for config in v1.SPECIES.values():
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

    for species, config in v1.SPECIES.items():
        masks, gene_counts = v1.build_gene_masks(
            config["gff"], config["chrom"], config["chrom_len"]
        )
        codes = v1.context_codes(masks)
        support, file_qc = v1.read_coverage_support(
            config["count_files"], config["chrom"], config["chrom_len"]
        )
        for row in file_qc:
            row["species"] = species
        all_file_qc.extend(file_qc)
        covered_ge1, covered_ge2 = v1.covered_counts_by_block(
            support, codes, config["chrom_len"]
        )
        pauses_all = v1.load_pauses(
            config["positive"],
            species,
            config["chrom"],
            config["chrom_len"],
            codes,
            support,
        )
        pauses_all["included_in_primary_analysis"] = (
            pauses_all["exact_position_sample_support"] >= 1
        )
        signal_positive = pauses_all["shared_summit_signal"].astype(float) > 0
        coverage_positive = pauses_all["included_in_primary_analysis"].astype(bool)
        signal_coverage_discordant = int((signal_positive != coverage_positive).sum())
        pauses = pauses_all.loc[coverage_positive].copy()
        all_pause_frames.append(pauses_all)

        summary_rows, pair_rows, block_rows = v1.bootstrap_species(
            species, pauses, covered_ge1, covered_ge2
        )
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
                "n_formal_pause_rows": len(pauses_all),
                "n_evaluable_pause_rows": len(pauses),
                "n_excluded_zero_coverage_pause_rows": int((~coverage_positive).sum()),
                "excluded_fraction": float((~coverage_positive).mean()),
                "n_unique_window_ids": pauses_all["window_id"].nunique(),
                "n_formal_context_mismatches": int(
                    (~pauses_all["context_matches_formal"]).sum()
                ),
                "n_signal_coverage_discordant": signal_coverage_discordant,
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

    fatal_checks = {
        "formal_context_mismatches": int(qc["n_formal_context_mismatches"].sum()),
        "signal_coverage_discordant": int(qc["n_signal_coverage_discordant"].sum()),
        "invalid_count_rows": int(qc["n_count_invalid_rows"].sum()),
        "duplicate_count_positions": int(
            qc["n_count_adjacent_duplicate_positions"].sum()
        ),
    }
    if any(fatal_checks.values()):
        raise RuntimeError(f"Fatal QC failure: {fatal_checks}")

    summary.to_csv(WORKDIR / "context_summary.tsv", sep="\t", index=False)
    pairwise.to_csv(WORKDIR / "pairwise_context_effects.tsv", sep="\t", index=False)
    block_summary.to_csv(
        WORKDIR / "block50kb_context_counts.tsv", sep="\t", index=False
    )
    count_qc.to_csv(WORKDIR / "rna3end_count_file_qc.tsv", sep="\t", index=False)
    qc.to_csv(WORKDIR / "analysis_qc.tsv", sep="\t", index=False)
    pause_annotated.to_csv(
        WORKDIR / "formal_pause_sites_context_audit.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    v1.plot_summary(
        summary, WORKDIR / "gene_structure_pausing_three_context_v2.png"
    )

    definition = {
        "analysis": "three strand-aware genomic contexts",
        "contexts": v1.CONTEXTS,
        "primary_density": "evaluable high-confidence shared-summit pauses per 1,000 strand-specific positions with RNA 3' end count > 0 in at least one formal sample",
        "secondary_strength": "median log2(shared-summit signal + 1) among evaluable formal pauses",
        "evaluability_rule": "exact-position RNA 3' end coverage in at least one formal sample; zero-coverage formal rows retained in audit output but excluded from endpoints",
        "uncertainty": f"{v1.N_BOOT} chromosome {v1.BLOCK_BP // 1000}-kb block bootstrap resamples",
        "bootstrap_seed": v1.BOOT_SEED,
        "positive_sets": {
            species: str(config["positive"])
            for species, config in v1.SPECIES.items()
        },
        "gff_files": {
            species: str(config["gff"])
            for species, config in v1.SPECIES.items()
        },
        "warning": "Raw cross-species signal levels are descriptive because library depth and sample count differ; primary inference is within species.",
    }
    (WORKDIR / "analysis_definition.json").write_text(
        json.dumps(definition, indent=2) + "\n"
    )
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
