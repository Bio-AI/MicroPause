#!/usr/bin/env python3
"""
analyze_pcr_dup_gc_confound_ecoli.py

诊断分析：PCR duplicate 标记是否被局部 GC 含量系统性驱动，以及在控制 GC
之后，pause site 相对 matched negative 的 duplicate rate 是否存在系统性差异。

依赖上游 run_regenerate_markdup_and_count_dup_ecoli.sh 产出的
results/qc_pcr_duplicate_diagnostic_v1/position_counts/{sample}.pos3end_dup_counts.tsv.gz
（列：chrom strand pos total_reads dup_reads，坐标规则与冻结主数据集完全一致）。

不修改、不重跑冻结主数据集 ecoli_posneg201.strict500_frozen.tsv，只读取它。

三个子分析：
  A. 基线：不分 pause/negative，全基因组按局部（summit ±50bp，101bp 窗）GC
     含量分箱，看 pooled duplicate rate 是否随 GC 走出经典“两端偏高”的曲线。
  B. 配对比较：对每一对 matched positive/negative 201bp 窗口，各自在窗口内
     找到本链上 pooled 3' end 计数最大的碱基（positive 天然就是 shared summit
     本身；negative 用完全相同的规则在其窗口内重新定位，保证两边定义对称、
     不是拿“负窗口的任意中点”和“正窗口特意挑出的计数峰值”做不公平比较），
     比较这个局部峰值位置上的 duplicate rate。同时按窗口级别 gc_content 分箱
     展示趋势。
  C. 信号强度分层：仅在 positive 内部，按 shared_summit_signal 三分位分组，
     看duplicate rate 是否随信号强度单调上升。

输出：
  pcr_dup_diagnostic_subA_gc_baseline.tsv
  pcr_dup_diagnostic_subB_paired_pos_vs_neg.tsv
  pcr_dup_diagnostic_subB_paired_summary.json
  pcr_dup_diagnostic_subC_signal_tercile.tsv
  pcr_dup_diagnostic_figure.png
  pcr_dup_diagnostic_summary.json   (供后续解读的结构化摘要，含关键数字与检验结果)
"""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path("/data/szhao_data/03_Bacterial")
DIAG_DIR = BASE / "results" / "qc_pcr_duplicate_diagnostic_v1"
POS_COUNT_DIR = DIAG_DIR / "position_counts"
OUT_DIR = DIAG_DIR / "analysis_v1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FROZEN_TSV = (
    BASE
    / "results/model_input/shared_summit_201bp_stratified_all_negative_v1"
    / "splits/block50kb_seed42_strict500_frozen/ecoli_posneg201.strict500_frozen.tsv"
)
REF_FASTA = BASE / "ref/ecoli_MG1655_NC_000913.3.fna"

SAMPLES = ["SRR1232430", "SRR1603659", "SRR24324338", "SRR24324339", "SRR24324340"]

MIN_COVERAGE_SUBA = 5  # 基线曲线只统计 total_reads>=5 的位点，避免低覆盖噪声主导
GC_WINDOW_HALF = 50    # 子分析A：局部GC用 ±50bp（101bp）窗口，与冻012特征工程一致的量级


def log(msg):
    print(msg, flush=True)


def load_reference():
    log("Loading reference FASTA ...")
    with open(REF_FASTA) as f:
        header = f.readline()
        assert header.startswith(">"), "unexpected FASTA format"
        seq = f.read().replace("\n", "").upper()
    log(f"  genome length = {len(seq):,} bp")
    return seq


def build_gc_prefix(seq):
    is_gc = np.frombuffer((seq).encode(), dtype=np.uint8)
    is_gc = np.isin(is_gc, [ord("G"), ord("C")]).astype(np.int64)
    prefix = np.zeros(len(is_gc) + 1, dtype=np.int64)
    prefix[1:] = np.cumsum(is_gc)
    return prefix


def local_gc_frac(prefix, genome_len, pos_1based, half):
    # pos_1based -> 0-based index p0 = pos_1based - 1; window [p0-half, p0+half] clipped
    p0 = pos_1based - 1
    lo = max(0, p0 - half)
    hi = min(genome_len, p0 + half + 1)
    if hi <= lo:
        return np.nan
    gc = prefix[hi] - prefix[lo]
    return gc / (hi - lo)


def load_pooled_counts():
    log("Loading and pooling per-sample position count tables ...")
    frames = []
    for s in SAMPLES:
        path = POS_COUNT_DIR / f"{s}.pos3end_dup_counts.tsv.gz"
        if not path.exists():
            sys.exit(f"ERROR: missing position count file for {s}: {path}")
        df = pd.read_csv(path, sep="\t")
        df["sample"] = s
        frames.append(df)
        log(f"  {s}: {len(df):,} positions")
    all_df = pd.concat(frames, ignore_index=True)
    pooled = (
        all_df.groupby(["chrom", "strand", "pos"], as_index=False)[["total_reads", "dup_reads"]]
        .sum()
    )
    log(f"  pooled positions (union across 5 samples): {len(pooled):,}")
    return pooled


def sub_analysis_A(pooled, gc_prefix, genome_len):
    log("Sub-analysis A: genome-wide duplicate rate vs local GC ...")
    df = pooled[pooled["total_reads"] >= MIN_COVERAGE_SUBA].copy()
    df["local_gc"] = [
        local_gc_frac(gc_prefix, genome_len, p, GC_WINDOW_HALF) for p in df["pos"].to_numpy()
    ]
    df = df.dropna(subset=["local_gc"])
    bins = np.arange(0, 1.01, 0.1)
    df["gc_bin"] = pd.cut(df["local_gc"], bins=bins, include_lowest=True)
    agg = df.groupby("gc_bin", observed=True).agg(
        n_positions=("pos", "size"),
        total_reads=("total_reads", "sum"),
        dup_reads=("dup_reads", "sum"),
    ).reset_index()
    agg["duplicate_rate_pct"] = 100 * agg["dup_reads"] / agg["total_reads"]
    agg["gc_bin"] = agg["gc_bin"].astype(str)
    out_path = OUT_DIR / "pcr_dup_diagnostic_subA_gc_baseline.tsv"
    agg.to_csv(out_path, sep="\t", index=False)
    log(f"  saved {out_path}")
    return agg, df


def find_local_max_in_window(pooled_idx, chrom, strand, start0, end0):
    """pooled_idx: dict (chrom,strand) -> (sorted pos array, total array, dup array)."""
    key = (chrom, strand)
    if key not in pooled_idx:
        return None
    pos_arr, total_arr, dup_arr = pooled_idx[key]
    lo = np.searchsorted(pos_arr, start0 + 1, side="left")
    hi = np.searchsorted(pos_arr, end0, side="right")
    if hi <= lo:
        return None
    seg_total = total_arr[lo:hi]
    seg_dup = dup_arr[lo:hi]
    seg_pos = pos_arr[lo:hi]
    j = np.argmax(seg_total)
    return int(seg_pos[j]), int(seg_total[j]), int(seg_dup[j])


def build_pooled_index(pooled):
    idx = {}
    for (chrom, strand), g in pooled.groupby(["chrom", "strand"]):
        g = g.sort_values("pos")
        idx[(chrom, strand)] = (
            g["pos"].to_numpy(),
            g["total_reads"].to_numpy(),
            g["dup_reads"].to_numpy(),
        )
    return idx


def sub_analysis_B_and_C(pooled, frozen):
    log("Sub-analysis B/C: paired positive vs matched-negative local-max duplicate rate ...")
    pooled_idx = build_pooled_index(pooled)

    positives = frozen[frozen["y_binary"] == 1].copy()
    negatives = frozen[frozen["y_binary"] == 0].copy()

    def annotate(df):
        recs = []
        for row in df.itertuples(index=False):
            res = find_local_max_in_window(pooled_idx, row.chrom, row.strand, row.start, row.end)
            if res is None:
                recs.append((np.nan, np.nan, np.nan))
            else:
                pos, total, dup = res
                recs.append((pos, total, dup))
        out = df.copy()
        out["local_max_pos"], out["local_max_total"], out["local_max_dup"] = zip(*recs)
        out["local_max_dup_rate_pct"] = 100 * out["local_max_dup"] / out["local_max_total"]
        return out

    positives = annotate(positives)
    negatives = annotate(negatives)

    n_pos_nolookup = positives["local_max_total"].isna().sum()
    n_neg_nolookup = negatives["local_max_total"].isna().sum()
    log(f"  positive windows with no covered 3'end position found: {n_pos_nolookup}")
    log(f"  negative windows with no covered 3'end position found: {n_neg_nolookup}")

    pos_small = positives[[
        "window_id", "gc_content", "shared_summit_signal", "split",
        "local_max_pos", "local_max_total", "local_max_dup", "local_max_dup_rate_pct",
    ]].rename(columns={c: f"pos_{c}" for c in [
        "gc_content", "local_max_pos", "local_max_total", "local_max_dup", "local_max_dup_rate_pct"
    ]})
    neg_small = negatives[[
        "matched_positive_id", "gc_content",
        "local_max_pos", "local_max_total", "local_max_dup", "local_max_dup_rate_pct",
    ]].rename(columns={c: f"neg_{c}" for c in [
        "gc_content", "local_max_pos", "local_max_total", "local_max_dup", "local_max_dup_rate_pct"
    ]})

    paired = pos_small.merge(
        neg_small, left_on="window_id", right_on="matched_positive_id", how="inner"
    )
    paired = paired.dropna(subset=["pos_local_max_total", "neg_local_max_total"])
    log(f"  matched pairs with valid duplicate-rate lookup on both sides: {len(paired):,}")

    paired["rate_diff_pos_minus_neg"] = (
        paired["pos_local_max_dup_rate_pct"] - paired["neg_local_max_dup_rate_pct"]
    )

    pair_out_path = OUT_DIR / "pcr_dup_diagnostic_subB_paired_pos_vs_neg.tsv"
    paired.to_csv(pair_out_path, sep="\t", index=False)
    log(f"  saved {pair_out_path}")

    # paired Wilcoxon signed-rank test on the difference
    wstat, wpval = stats.wilcoxon(
        paired["pos_local_max_dup_rate_pct"], paired["neg_local_max_dup_rate_pct"]
    )
    mean_diff = paired["rate_diff_pos_minus_neg"].mean()
    median_diff = paired["rate_diff_pos_minus_neg"].median()
    ci_lo, ci_hi = np.percentile(paired["rate_diff_pos_minus_neg"], [2.5, 97.5])

    # GC-binned pooled comparison (not just paired, also a group-level check)
    gc_bins = np.arange(0, 1.01, 0.1)
    paired["gc_bin"] = pd.cut(paired["pos_gc_content"], bins=gc_bins, include_lowest=True)
    gc_group = paired.groupby("gc_bin", observed=True).agg(
        n_pairs=("window_id", "size"),
        pos_total=("pos_local_max_total", "sum"),
        pos_dup=("pos_local_max_dup", "sum"),
        neg_total=("neg_local_max_total", "sum"),
        neg_dup=("neg_local_max_dup", "sum"),
    ).reset_index()
    gc_group["pos_dup_rate_pct"] = 100 * gc_group["pos_dup"] / gc_group["pos_total"]
    gc_group["neg_dup_rate_pct"] = 100 * gc_group["neg_dup"] / gc_group["neg_total"]
    gc_group["gc_bin"] = gc_group["gc_bin"].astype(str)
    gc_group_path = OUT_DIR / "pcr_dup_diagnostic_subB_gc_binned_group_comparison.tsv"
    gc_group.to_csv(gc_group_path, sep="\t", index=False)
    log(f"  saved {gc_group_path}")

    subB_summary = {
        "n_matched_pairs_analyzed": int(len(paired)),
        "n_positive_windows_no_lookup": int(n_pos_nolookup),
        "n_negative_windows_no_lookup": int(n_neg_nolookup),
        "pos_mean_dup_rate_pct": float(paired["pos_local_max_dup_rate_pct"].mean()),
        "neg_mean_dup_rate_pct": float(paired["neg_local_max_dup_rate_pct"].mean()),
        "mean_diff_pos_minus_neg_pct": float(mean_diff),
        "median_diff_pos_minus_neg_pct": float(median_diff),
        "diff_95pct_range_pct": [float(ci_lo), float(ci_hi)],
        "wilcoxon_signed_rank_statistic": float(wstat),
        "wilcoxon_signed_rank_pvalue": float(wpval),
    }
    with open(OUT_DIR / "pcr_dup_diagnostic_subB_paired_summary.json", "w") as f:
        json.dump(subB_summary, f, indent=2)
    log(f"  subB summary: {subB_summary}")

    # ---- Sub-analysis C: signal tercile within positives ----
    log("Sub-analysis C: duplicate rate by pause-signal tercile (positives only) ...")
    pos_valid = positives.dropna(subset=["local_max_total", "shared_summit_signal"]).copy()
    pos_valid["signal_tercile"] = pd.qcut(
        pos_valid["shared_summit_signal"], 3, labels=["low", "mid", "high"]
    )
    tercile_agg = pos_valid.groupby("signal_tercile", observed=True).agg(
        n_windows=("window_id", "size"),
        total_reads=("local_max_total", "sum"),
        dup_reads=("local_max_dup", "sum"),
        mean_signal=("shared_summit_signal", "mean"),
    ).reset_index()
    tercile_agg["duplicate_rate_pct"] = 100 * tercile_agg["dup_reads"] / tercile_agg["total_reads"]
    tercile_path = OUT_DIR / "pcr_dup_diagnostic_subC_signal_tercile.tsv"
    tercile_agg.to_csv(tercile_path, sep="\t", index=False)
    log(f"  saved {tercile_path}")

    spearman_r, spearman_p = stats.spearmanr(
        pos_valid["shared_summit_signal"], pos_valid["local_max_dup_rate_pct"]
    )
    subC_summary = {
        "n_positive_windows_analyzed": int(len(pos_valid)),
        "spearman_r_signal_vs_dup_rate": float(spearman_r),
        "spearman_pvalue": float(spearman_p),
    }
    log(f"  subC summary: {subC_summary}")

    return paired, gc_group, tercile_agg, subB_summary, subC_summary


def make_figure(subA_agg, gc_group, tercile_agg, paired):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    ax = axes[0]
    x = np.arange(len(subA_agg))
    ax.plot(x, subA_agg["duplicate_rate_pct"], marker="o", color="#444444")
    ax.set_xticks(x)
    ax.set_xticklabels(subA_agg["gc_bin"], rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Local GC content bin (101 bp window)")
    ax.set_ylabel("Duplicate rate (%)")
    ax.set_title("A. Genome-wide baseline:\nduplicate rate vs local GC")

    ax = axes[1]
    xg = np.arange(len(gc_group))
    width = 0.35
    ax.bar(xg - width / 2, gc_group["pos_dup_rate_pct"], width, label="Pause (local max)", color="#c0392b")
    ax.bar(xg + width / 2, gc_group["neg_dup_rate_pct"], width, label="Matched negative (local max)", color="#2980b9")
    ax.set_xticks(xg)
    ax.set_xticklabels(gc_group["gc_bin"], rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Window-level GC content bin")
    ax.set_ylabel("Duplicate rate (%)")
    ax.set_title("B. GC-matched comparison:\npause vs matched negative")
    ax.legend(fontsize=8)

    ax = axes[2]
    order = ["low", "mid", "high"]
    tercile_agg2 = tercile_agg.set_index("signal_tercile").loc[order].reset_index()
    ax.bar(range(3), tercile_agg2["duplicate_rate_pct"], color="#8e44ad")
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{t}\n(n={n})" for t, n in zip(order, tercile_agg2["n_windows"])])
    ax.set_xlabel("Pause-signal tercile (shared_summit_signal)")
    ax.set_ylabel("Duplicate rate (%)")
    ax.set_title("C. Within pause sites:\nduplicate rate vs signal strength")

    fig.tight_layout()
    out_path = OUT_DIR / "pcr_dup_diagnostic_figure.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"saved figure: {out_path}")


def main():
    seq = load_reference()
    gc_prefix = build_gc_prefix(seq)
    genome_len = len(seq)

    pooled = load_pooled_counts()

    frozen_cols = [
        "chrom", "strand", "start", "end", "window_id", "y_binary",
        "center_1based", "matched_positive_id", "gc_content",
        "shared_summit_signal", "split",
    ]
    frozen = pd.read_csv(FROZEN_TSV, sep="\t", usecols=frozen_cols)
    log(f"Loaded frozen dataset: {len(frozen):,} rows "
        f"({(frozen.y_binary==1).sum():,} positive / {(frozen.y_binary==0).sum():,} negative)")

    subA_agg, _ = sub_analysis_A(pooled, gc_prefix, genome_len)
    paired, gc_group, tercile_agg, subB_summary, subC_summary = sub_analysis_B_and_C(pooled, frozen)

    make_figure(subA_agg, gc_group, tercile_agg, paired)

    overall_summary = {
        "subA_genome_wide_gc_baseline": subA_agg.to_dict(orient="records"),
        "subB_paired_pos_vs_neg": subB_summary,
        "subC_signal_tercile": subC_summary,
    }
    with open(OUT_DIR / "pcr_dup_diagnostic_summary.json", "w") as f:
        json.dump(overall_summary, f, indent=2)
    log(f"Saved overall summary: {OUT_DIR / 'pcr_dup_diagnostic_summary.json'}")
    log("ALL DONE")


if __name__ == "__main__":
    main()
