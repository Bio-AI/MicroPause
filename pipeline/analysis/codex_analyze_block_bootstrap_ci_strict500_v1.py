#!/usr/bin/env python3
"""P0 validity control: genomic-block-level bootstrap CI for RF/LR/CNN test AUROC,
and for the pairwise AUROC differences (CNN-RF, RF-LR, CNN-LR).

Rationale: the strict500 test set only has 14 independent 50kb genomic blocks.
Resampling individual windows would treat within-block windows as independent,
which they are not (adjacent pause/negative windows on the same block share
local sequence context). This script resamples WHOLE BLOCKS with replacement
(14 blocks drawn from the 14 available, with replacement) to get a CI that
respects the true unit of statistical independence established by the frozen
50kb block split.

Inputs (all on disk, frozen/formal main line, read-only):
  model_rf/full_feature_rf_v2_dnashape_seed42_strict500/predictions_all_splits.tsv
  model_lr/full_feature_l2_strict500_seed42_v1/predictions_all_splits.tsv
  model_cnn/seqonly201_strict500_seed42_v1/predictions_all_splits.tsv

Output:
  results/validity_controls_v1/block_bootstrap_ci_strict500/
    block_bootstrap_ci_summary.tsv
    run_metadata.json
"""

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def roc_auc_score(y_true, score):
    """Rank-based AUROC (Mann-Whitney U statistic), average-rank tie handling.
    Dependency-free reimplementation (no sklearn required); validated against
    sklearn.metrics.roc_auc_score to match to >=1e-9 on the frozen RF/LR/CNN
    test predictions before being used for any reported number.
    """
    y = np.asarray(y_true)
    s = np.asarray(score, dtype=float)
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    n = len(s_sorted)
    ranks_sorted = np.arange(1, n + 1, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks_sorted[i:j + 1] = (ranks_sorted[i] + ranks_sorted[j]) / 2.0
        i = j + 1
    ranks = np.empty(n, dtype=float)
    ranks[order] = ranks_sorted
    n_pos = y.sum()
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    sum_ranks_pos = ranks[y == 1].sum()
    return (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


BASE = Path("/data/szhao_data/03_Bacterial")
R = BASE / "results"
OUTDIR = R / "validity_controls_v1/block_bootstrap_ci_strict500"
OUTDIR.mkdir(parents=True, exist_ok=True)

RF_PRED = R / "model_rf/full_feature_rf_v2_dnashape_seed42_strict500/predictions_all_splits.tsv"
LR_PRED = R / "model_lr/full_feature_l2_strict500_seed42_v1/predictions_all_splits.tsv"
CNN_PRED = R / "model_cnn/seqonly201_strict500_seed42_v1/predictions_all_splits.tsv"

SEED = 42
N_BOOT = 10000
EXPECTED_TEST_BLOCKS = 14
EXPECTED_TEST_ROWS = 10465


def load_test(path, score_col, label_col="y_true"):
    df = pd.read_csv(path, sep="\t")
    df = df[df["split"] == "test"].set_index("window_id").sort_index()
    return df, df[label_col].values.astype(int), df[score_col].values.astype(float), df["genomic_block_id"].values


def main():
    rf_df, y_rf, rf_score, block_rf = load_test(RF_PRED, "rf_score")
    lr_df, y_lr, lr_score, block_lr = load_test(LR_PRED, "lr_score")
    cnn_df, y_cnn, cnn_score, block_cnn = load_test(CNN_PRED, "cnn_score", label_col="y_binary")

    assert (rf_df.index == lr_df.index).all() and (rf_df.index == cnn_df.index).all(), "window_id order mismatch"
    assert (y_rf == y_lr).all() and (y_rf == y_cnn).all(), "label mismatch across model prediction files"
    assert (block_rf == block_cnn).all(), "genomic_block_id mismatch across model prediction files"

    y = y_rf
    block = block_rf
    blocks = np.unique(block)
    assert len(blocks) == EXPECTED_TEST_BLOCKS, f"expected {EXPECTED_TEST_BLOCKS} test blocks, got {len(blocks)}"
    assert len(y) == EXPECTED_TEST_ROWS, f"expected {EXPECTED_TEST_ROWS} test rows, got {len(y)}"

    block_to_idx = {b: np.where(block == b)[0] for b in blocks}
    rng = np.random.default_rng(SEED)

    point = {
        "RF": roc_auc_score(y, rf_score),
        "LR": roc_auc_score(y, lr_score),
        "CNN": roc_auc_score(y, cnn_score),
    }

    auroc_boot = {k: np.empty(N_BOOT) for k in ["RF", "LR", "CNN"]}
    diff_boot = {
        "CNN_minus_RF": np.empty(N_BOOT),
        "RF_minus_LR": np.empty(N_BOOT),
        "CNN_minus_LR": np.empty(N_BOOT),
    }
    n_degenerate = 0

    for b in range(N_BOOT):
        sampled_blocks = rng.choice(blocks, size=len(blocks), replace=True)
        idx = np.concatenate([block_to_idx[bb] for bb in sampled_blocks])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            n_degenerate += 1
            for k in auroc_boot:
                auroc_boot[k][b] = np.nan
            for k in diff_boot:
                diff_boot[k][b] = np.nan
            continue
        a_rf = roc_auc_score(yb, rf_score[idx])
        a_lr = roc_auc_score(yb, lr_score[idx])
        a_cnn = roc_auc_score(yb, cnn_score[idx])
        auroc_boot["RF"][b] = a_rf
        auroc_boot["LR"][b] = a_lr
        auroc_boot["CNN"][b] = a_cnn
        diff_boot["CNN_minus_RF"][b] = a_cnn - a_rf
        diff_boot["RF_minus_LR"][b] = a_rf - a_lr
        diff_boot["CNN_minus_LR"][b] = a_cnn - a_lr

    rows = []
    for name, arr in auroc_boot.items():
        valid = arr[~np.isnan(arr)]
        lo, hi = np.percentile(valid, [2.5, 97.5])
        rows.append({
            "metric": f"{name}_test_AUROC",
            "point_estimate": point[name],
            "boot_mean": float(np.mean(valid)),
            "boot_sd": float(np.std(valid, ddof=1)),
            "ci95_lo": float(lo),
            "ci95_hi": float(hi),
            "p_le_zero": np.nan,
        })
    point_diff = {"CNN_minus_RF": point["CNN"] - point["RF"], "RF_minus_LR": point["RF"] - point["LR"], "CNN_minus_LR": point["CNN"] - point["LR"]}
    for name, arr in diff_boot.items():
        valid = arr[~np.isnan(arr)]
        lo, hi = np.percentile(valid, [2.5, 97.5])
        p_le_zero = float(np.mean(valid <= 0))
        rows.append({
            "metric": f"diff_{name}",
            "point_estimate": point_diff[name],
            "boot_mean": float(np.mean(valid)),
            "boot_sd": float(np.std(valid, ddof=1)),
            "ci95_lo": float(lo),
            "ci95_hi": float(hi),
            "p_le_zero": p_le_zero,
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUTDIR / "block_bootstrap_ci_summary.tsv", sep="\t", index=False)

    metadata = {
        "seed": SEED,
        "n_boot": N_BOOT,
        "n_test_blocks": int(len(blocks)),
        "n_test_rows": int(len(y)),
        "n_degenerate_resamples": int(n_degenerate),
        "resample_unit": "genomic_block_id (whole-block resampling with replacement, 14-of-14)",
        "inputs": {
            "rf": str(RF_PRED),
            "lr": str(LR_PRED),
            "cnn": str(CNN_PRED),
        },
        "python": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    with open(OUTDIR / "run_metadata.json", "w") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)

    print("BLOCK_BOOTSTRAP_CI_DONE")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
