#!/usr/bin/env python3
"""Summarize the v2 transfer analysis using paired target block bootstrap."""
from pathlib import Path

import bsubtilis_summarize_feature_subset_transfer_bootstrap_v1 as base


ROOT = Path(
    "/data/szhao_data/03_Bacterial/species/bsubtilis/results/"
    "cross_species_feature_transfer/full_10groups_plus_controls_rf_lr_v3"
)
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


if __name__ == "__main__":
    base.ROOT = ROOT
    base.VARIANTS = VARIANTS
    base.main()
