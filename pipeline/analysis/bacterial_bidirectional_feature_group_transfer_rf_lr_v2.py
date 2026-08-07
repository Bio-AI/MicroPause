#!/usr/bin/env python3
"""Run the frozen bidirectional transfer workflow for 10 feature groups plus controls."""
from __future__ import annotations

from pathlib import Path

import numpy as np

import bsubtilis_bidirectional_feature_subset_transfer_rf_lr_v1 as base


OUTROOT = Path(
    "/data/szhao_data/03_Bacterial/species/bsubtilis/results/"
    "cross_species_feature_transfer/full_10groups_plus_controls_rf_lr_v2"
)

# Order is shared with the summary and plotting scripts.
VARIANTS = (
    "full",
    "shape_only",
    "positional_only",
    "kmer3_only",
    "kmer4_only",
    "kmer5_only",
    "gc_composition_only",
    "stacking_energy_only",
    "rna_dna_hybrid_only",
    "rna_hairpin_mfe_only",
    "g4_only",
    "kmer345_only",
    "no_shape",
)

VARIANT_GROUPS = {
    "shape_only": ("DNA_shape_DNAshapeR",),
    "positional_only": ("positional_nucleotide",),
    "kmer3_only": ("kmer3",),
    "kmer4_only": ("kmer4",),
    "kmer5_only": ("kmer5",),
    "gc_composition_only": ("GC_composition",),
    "stacking_energy_only": ("stacking_energy",),
    "rna_dna_hybrid_only": ("RNA_DNA_hybrid_approx",),
    "rna_hairpin_mfe_only": ("RNA_hairpin_MFE",),
    "g4_only": ("G4_features_python",),
    "kmer345_only": ("kmer3", "kmer4", "kmer5"),
}

EXPECTED_FEATURE_COUNTS = {
    "full": 1827,
    "shape_only": 225,
    "positional_only": 160,
    "kmer3_only": 64,
    "kmer4_only": 256,
    "kmer5_only": 1024,
    "gc_composition_only": 15,
    "stacking_energy_only": 21,
    "rna_dna_hybrid_only": 24,
    "rna_hairpin_mfe_only": 6,
    "g4_only": 32,
    "kmer345_only": 1344,
    "no_shape": 1602,
}


def variant_indices(features, variant: str) -> np.ndarray:
    groups = features["feature_group"].astype(str).to_numpy()
    if variant == "full":
        selected = np.arange(len(features), dtype=int)
    elif variant == "no_shape":
        selected = np.flatnonzero(groups != "DNA_shape_DNAshapeR")
    elif variant in VARIANT_GROUPS:
        selected = np.flatnonzero(np.isin(groups, VARIANT_GROUPS[variant]))
    else:
        raise ValueError(f"Unknown variant: {variant}")
    expected = EXPECTED_FEATURE_COUNTS[variant]
    if len(selected) != expected:
        observed_groups = sorted(set(groups[selected]))
        raise RuntimeError(
            f"{variant}: expected {expected} features, found {len(selected)}; "
            f"groups={observed_groups}"
        )
    return selected


if __name__ == "__main__":
    base.OUTROOT = OUTROOT
    base.VARIANTS = VARIANTS
    base.TASKS = tuple(
        (direction, variant)
        for direction in ("ecoli_to_bsubtilis", "bsubtilis_to_ecoli")
        for variant in VARIANTS
    )
    base.variant_indices = variant_indices
    base.main()
