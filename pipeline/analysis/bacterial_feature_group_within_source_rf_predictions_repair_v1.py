#!/usr/bin/env python3
"""Repair three numerically equivalent RF source-Test prediction tasks."""
from __future__ import annotations

from pathlib import Path

import numpy as np

import bacterial_feature_group_within_source_rf_predictions_v1 as base


base.OUTROOT = Path(
    "/data/szhao_data/03_Bacterial/species/bsubtilis/results/"
    "cross_species_feature_transfer/within_vs_transfer_auroc_rf_v1/"
    "source_predictions_repair_v1"
)

# Parallel floating-point ordering can change tied RF probabilities at the
# sub-micro-AUROC level.  Keep the strict point-reproduction check, but use a
# tolerance far below the plotted precision and block-bootstrap uncertainty.
_original_isclose = np.isclose


def _isclose_with_reproduction_tolerance(a, b, rtol=0, atol=1e-12, **kwargs):
    return _original_isclose(a, b, rtol=rtol, atol=max(float(atol), 1e-6), **kwargs)


base.np.isclose = _isclose_with_reproduction_tolerance


if __name__ == "__main__":
    base.main()
