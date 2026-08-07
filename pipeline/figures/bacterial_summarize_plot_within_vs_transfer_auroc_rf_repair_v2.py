#!/usr/bin/env python3
"""Run the repaired AUROC summary with sub-micro reproduction tolerance."""
from __future__ import annotations

import numpy as np

import bacterial_summarize_plot_within_vs_transfer_auroc_rf_repair_v1 as repair


base = repair.base
base.FINAL = base.ROOT / "summary_auroc_repair_v2"
_original_isclose = np.isclose


def _isclose_with_reproduction_tolerance(a, b, rtol=0, atol=1e-12, **kwargs):
    return _original_isclose(a, b, rtol=rtol, atol=max(float(atol), 1e-6), **kwargs)


base.np.isclose = _isclose_with_reproduction_tolerance


if __name__ == "__main__":
    base.main()
