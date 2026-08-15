#!/usr/bin/env python3
"""Estimate paired Full-minus-feature-set AUROC contrasts from block bootstraps."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


VARIANTS = (
    "shape_only", "positional_only", "kmer3_only", "kmer4_only", "kmer5_only",
    "gc_composition_only", "stacking_energy_only", "rna_dna_hybrid_only",
    "rna_hairpin_mfe_only", "g4_only", "no_shape",
)
EXPECTED_FEATURE_COUNTS = {
    "shape_only": 225, "positional_only": 160, "kmer3_only": 64,
    "kmer4_only": 256, "kmer5_only": 1024, "gc_composition_only": 15,
    "stacking_energy_only": 21, "rna_dna_hybrid_only": 24,
    "rna_hairpin_mfe_only": 6, "g4_only": 32, "no_shape": 1602,
}
DIRECTIONS = ("ecoli_to_bsubtilis", "bsubtilis_to_ecoli")


def atomic_tsv(table: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    table.to_csv(temporary, sep="\t", index=False)
    temporary.replace(path)


def atomic_json(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    output = np.empty_like(adjusted)
    output[order] = np.minimum(adjusted, 1.0)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-root", required=True)
    parser.add_argument("--work-dir", required=True)
    args = parser.parse_args()

    summary_root = Path(args.summary_root).resolve()
    work_dir = Path(args.work_dir).resolve()
    if summary_root.name != "summary" or summary_root.is_symlink():
        raise RuntimeError("Invalid feature-set summary root")
    if (summary_root / "RESULT_COMPLETE").read_text(encoding="utf-8").strip() != "PASS":
        raise RuntimeError("Input summary is not marked PASS")
    if work_dir.parent != summary_root or work_dir.exists() or work_dir.is_symlink():
        raise RuntimeError("Work directory must be a new direct child of summary")

    metrics = pd.read_csv(summary_root / "target_test_metrics.tsv", sep="\t")
    bootstrap = pd.read_csv(summary_root / "target_test_block_bootstrap.tsv", sep="\t")
    if set(metrics["direction"]) != set(DIRECTIONS) or set(metrics["variant"]) != {"full", *VARIANTS}:
        raise RuntimeError("Unexpected target metric coverage")
    if set(bootstrap["direction"]) != set(DIRECTIONS) or set(bootstrap["variant"]) != {"full", *VARIANTS}:
        raise RuntimeError("Unexpected bootstrap coverage")

    records = []
    for direction in DIRECTIONS:
        full_point = metrics.loc[(metrics["direction"] == direction) & (metrics["variant"] == "full")].iloc[0]
        full_bootstrap = bootstrap.loc[(bootstrap["direction"] == direction) & (bootstrap["variant"] == "full"), ["replicate", "auroc"]].rename(columns={"auroc": "full_auroc"})
        for order, variant in enumerate(VARIANTS, start=1):
            point = metrics.loc[(metrics["direction"] == direction) & (metrics["variant"] == variant)].iloc[0]
            feature_bootstrap = bootstrap.loc[(bootstrap["direction"] == direction) & (bootstrap["variant"] == variant), ["replicate", "auroc"]].rename(columns={"auroc": "variant_auroc"})
            paired = full_bootstrap.merge(feature_bootstrap, on="replicate", how="inner", validate="one_to_one")
            if len(paired) != 1000:
                raise RuntimeError(f"Expected 1,000 paired bootstrap samples for {direction}/{variant}")
            delta = paired["full_auroc"].to_numpy() - paired["variant_auroc"].to_numpy()
            standard_error = float(np.std(delta, ddof=1))
            point_delta = float(full_point["auroc"] - point["auroc"])
            z_value = point_delta / standard_error if standard_error > 0 else np.nan
            p_wald = math.erfc(abs(z_value) / math.sqrt(2.0)) if np.isfinite(z_value) else np.nan
            records.append({
                "direction": direction,
                "variant_order": order,
                "variant": variant,
                "n_features": int(EXPECTED_FEATURE_COUNTS[variant]),
                "comparison": "full_minus_variant",
                "full_auroc": float(full_point["auroc"]),
                "variant_auroc": float(point["auroc"]),
                "delta_auroc": point_delta,
                "ci_lower_2.5pct": float(np.quantile(delta, 0.025)),
                "ci_upper_97.5pct": float(np.quantile(delta, 0.975)),
                "paired_bootstrap_se": standard_error,
                "z_wald": z_value,
                "p_wald_two_sided": p_wald,
                "bootstrap_delta_positive_fraction": float(np.mean(delta > 0)),
                "bootstrap_replicates": int(len(delta)),
                "bootstrap_unit": "target_genomic_block50kb",
            })

    contrasts = pd.DataFrame(records)
    contrasts["q_bh_22_auroc_contrasts"] = benjamini_hochberg(contrasts["p_wald_two_sided"].to_numpy())
    contrasts["q_significant_0.05"] = contrasts["q_bh_22_auroc_contrasts"] < 0.05
    contrasts = contrasts.sort_values(["direction", "variant_order"]).reset_index(drop=True)

    work_dir.mkdir()
    atomic_tsv(contrasts, work_dir / "paired_full_minus_variant_auroc.tsv")
    atomic_json({
        "status": "complete",
        "comparison": "paired Full-minus-variant target-Test AUROC",
        "contrasts": int(len(contrasts)),
        "multiple_testing": "two-sided paired block-bootstrap Wald tests; Benjamini-Hochberg correction across 22 AUROC contrasts",
        "bootstrap": "existing aligned 1,000 target 50-kb genomic-block resamples",
        "interpretation": "positive delta means Full AUROC exceeds the feature-set AUROC",
    }, work_dir / "output_manifest.json")
    (work_dir / "RESULT_COMPLETE").write_text("PASS\n", encoding="utf-8")
    print(contrasts.to_string(index=False), flush=True)
    print(f"RESULT_COMPLETE\t{work_dir}", flush=True)


if __name__ == "__main__":
    main()
