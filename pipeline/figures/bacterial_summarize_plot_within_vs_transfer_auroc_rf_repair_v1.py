#!/usr/bin/env python3
"""Summarize original tasks with fallback to the three repair outputs."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import bacterial_summarize_plot_within_vs_transfer_auroc_rf_v1 as base


REPAIR_ROOT = base.ROOT / "source_predictions_repair_v1"
base.FINAL = base.ROOT / "summary_auroc_repair_v1"


def load_prediction_with_repair(direction: str, variant: str, role: str) -> pd.DataFrame:
    if role == "within":
        candidates = (
            base.SOURCE_ROOT / direction / variant,
            REPAIR_ROOT / direction / variant,
        )
        completed = [
            task_dir
            for task_dir in candidates
            if (task_dir / "TASK_COMPLETE").is_file()
            and (task_dir / "source_test_predictions.tsv.gz").is_file()
        ]
        if len(completed) != 1:
            raise RuntimeError(
                f"Expected exactly one completed source prediction for "
                f"{direction} {variant}; found {completed}"
            )
        frame = pd.read_csv(completed[0] / "source_test_predictions.tsv.gz", sep="\t")
    else:
        path = base.OLDROOT / direction / variant / "target_predictions_val_test.tsv.gz"
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, sep="\t")
        frame = frame.loc[(frame["model"] == "RF") & (frame["split"] == "test")].copy()
        frame["evaluation_role"] = "target"
    if frame.duplicated("window_id").any():
        raise RuntimeError(f"Duplicate Test prediction IDs: {direction} {variant} {role}")
    if frame["y_binary"].nunique() != 2:
        raise RuntimeError(f"Missing class: {direction} {variant} {role}")
    return frame


base.load_prediction = load_prediction_with_repair


if __name__ == "__main__":
    base.main()
