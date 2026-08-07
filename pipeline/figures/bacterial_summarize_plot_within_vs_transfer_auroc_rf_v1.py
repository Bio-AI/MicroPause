#!/usr/bin/env python3
"""Combine within-species and zero-shot RF AUROC with block-bootstrap CIs."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score


ROOT = Path(
    "/data/szhao_data/03_Bacterial/species/bsubtilis/results/"
    "cross_species_feature_transfer/within_vs_transfer_auroc_rf_v1"
)
SOURCE_ROOT = ROOT / "source_predictions"
OLDROOT = Path(
    "/data/szhao_data/03_Bacterial/species/bsubtilis/results/"
    "cross_species_feature_transfer/full_10groups_plus_controls_rf_lr_v3"
)
FINAL = ROOT / "summary_auroc_v1"
DIRECTIONS = ("ecoli_to_bsubtilis", "bsubtilis_to_ecoli")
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
)
FEATURE_COUNTS = {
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
}
DISPLAY = {
    "full": "Full\n(1,827)",
    "shape_only": "DNA shape\n(225)",
    "positional_only": "Positional nt\n(160)",
    "kmer3_only": "3-mer\n(64)",
    "kmer4_only": "4-mer\n(256)",
    "kmer5_only": "5-mer\n(1,024)",
    "gc_composition_only": "GC / composition\n(15)",
    "stacking_energy_only": "Stacking energy\n(21)",
    "rna_dna_hybrid_only": "RNA–DNA hybrid\n(24)",
    "rna_hairpin_mfe_only": "Hairpin / MFE\n(6)",
    "g4_only": "G4\n(32)",
}
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 20260805


def atomic_tsv(frame: pd.DataFrame, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, sep="\t", index=False)
    os.replace(temp, path)


def atomic_json(payload: dict, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def block_bootstrap_auc(frame: pd.DataFrame, seed: int) -> np.ndarray:
    frame = frame.sort_values("window_id").reset_index(drop=True)
    blocks = np.array(sorted(frame["genomic_block_id"].astype(str).unique()))
    memberships = {
        block: np.flatnonzero(frame["genomic_block_id"].astype(str).to_numpy() == block)
        for block in blocks
    }
    y = frame["y_binary"].astype(np.int8).to_numpy()
    score = frame["score"].astype(float).to_numpy()
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = rng.choice(blocks, size=len(blocks), replace=True)
        idx = np.concatenate([memberships[block] for block in sampled])
        if np.unique(y[idx]).size != 2:
            raise RuntimeError("Bootstrap replicate lacks both classes")
        values.append(float(roc_auc_score(y[idx], score[idx])))
    return np.asarray(values, dtype=float)


def load_prediction(direction: str, variant: str, role: str) -> pd.DataFrame:
    if role == "within":
        path = SOURCE_ROOT / direction / variant / "source_test_predictions.tsv.gz"
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, sep="\t")
    else:
        path = OLDROOT / direction / variant / "target_predictions_val_test.tsv.gz"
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


def build_source_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    bootstrap_rows = []
    for d_index, direction in enumerate(DIRECTIONS):
        source = "ecoli" if direction.startswith("ecoli") else "bsubtilis"
        target = "bsubtilis" if source == "ecoli" else "ecoli"
        for v_index, variant in enumerate(VARIANTS):
            prior = pd.read_csv(OLDROOT / direction / variant / "metrics.tsv", sep="\t")
            for r_index, role in enumerate(("within", "transfer")):
                evaluation_role = "source" if role == "within" else "target"
                expected_row = prior.loc[
                    (prior["model"] == "RF")
                    & (prior["evaluation_role"] == evaluation_role)
                    & (prior["split"] == "test")
                ]
                if len(expected_row) != 1:
                    raise RuntimeError(f"Missing prior metric: {direction} {variant} {role}")
                prediction = load_prediction(direction, variant, role)
                point = float(
                    roc_auc_score(
                        prediction["y_binary"].astype(int), prediction["score"].astype(float)
                    )
                )
                expected = float(expected_row.iloc[0]["auroc"])
                if not np.isclose(point, expected, atol=1e-12, rtol=0):
                    raise RuntimeError(
                        f"Metric mismatch: {direction} {variant} {role}: {point} vs {expected}"
                    )
                seed = BOOTSTRAP_SEED + d_index * 1000 + r_index * 100 + v_index
                values = block_bootstrap_auc(prediction, seed)
                rows.append(
                    {
                        "direction": direction,
                        "training_species": source,
                        "evaluation_species": source if role == "within" else target,
                        "evaluation_type": role,
                        "variant": variant,
                        "variant_order": v_index + 1,
                        "n_features": FEATURE_COUNTS[variant],
                        "n_test": int(len(prediction)),
                        "positive": int((prediction["y_binary"] == 1).sum()),
                        "negative": int((prediction["y_binary"] == 0).sum()),
                        "auroc": point,
                        "auroc_ci_lower_2.5pct": float(np.quantile(values, 0.025)),
                        "auroc_ci_upper_97.5pct": float(np.quantile(values, 0.975)),
                        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                        "bootstrap_unit": "evaluation-genome 50-kb genomic block",
                        "rf_seed": 42,
                    }
                )
                bootstrap_rows.extend(
                    {
                        "direction": direction,
                        "evaluation_type": role,
                        "variant": variant,
                        "replicate": replicate,
                        "auroc": value,
                    }
                    for replicate, value in enumerate(values)
                )
    source_data = pd.DataFrame(rows)
    bootstraps = pd.DataFrame(bootstrap_rows)
    if len(source_data) != len(DIRECTIONS) * len(VARIANTS) * 2:
        raise RuntimeError("Unexpected source-data row count")
    if source_data.isna().any().any():
        raise RuntimeError("Missing source-data value")
    return source_data, bootstraps


def transfer_summary(source_data: pd.DataFrame) -> pd.DataFrame:
    within = source_data.loc[source_data["evaluation_type"] == "within"].copy()
    transfer = source_data.loc[source_data["evaluation_type"] == "transfer"].copy()
    keep = ["direction", "variant"]
    within = within[keep + ["auroc"]].rename(columns={"auroc": "within_auroc"})
    transfer = transfer[keep + ["auroc"]].rename(columns={"auroc": "transfer_auroc"})
    result = within.merge(transfer, on=keep, validate="one_to_one")
    result["transfer_gap"] = result["transfer_auroc"] - result["within_auroc"]
    result["excess_auroc_retained_fraction"] = (
        (result["transfer_auroc"] - 0.5) / (result["within_auroc"] - 0.5)
    )
    return result


def plot_figure(source_data: pd.DataFrame, output: Path) -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )
    within_color = "#1B7F79"
    transfer_color = "#E07A5F"
    x = np.arange(len(VARIANTS), dtype=float)
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(17.2, 7.2), sharey=True)
    panel_info = (
        (
            "ecoli_to_bsubtilis",
            "A  Models trained in E. coli",
            "E. coli → E. coli",
            "E. coli → B. subtilis",
        ),
        (
            "bsubtilis_to_ecoli",
            "B  Models trained in B. subtilis",
            "B. subtilis → B. subtilis",
            "B. subtilis → E. coli",
        ),
    )
    for ax, (direction, title, within_label, transfer_label) in zip(axes, panel_info):
        subset = source_data.loc[source_data["direction"] == direction].copy()
        subset["variant"] = pd.Categorical(subset["variant"], VARIANTS, ordered=True)
        subset = subset.sort_values(["variant", "evaluation_type"])
        values = {}
        for role in ("within", "transfer"):
            current = subset.loc[subset["evaluation_type"] == role].set_index("variant").loc[list(VARIANTS)]
            values[role] = current
        for role, offset, color, label, hatch in (
            ("within", -width / 2, within_color, within_label, None),
            ("transfer", width / 2, transfer_color, transfer_label, "//"),
        ):
            current = values[role]
            y = current["auroc"].to_numpy(float)
            lo = current["auroc_ci_lower_2.5pct"].to_numpy(float)
            hi = current["auroc_ci_upper_97.5pct"].to_numpy(float)
            xpos = x + offset
            bars = ax.bar(
                xpos,
                y - 0.5,
                width=width,
                bottom=0.5,
                color=color,
                edgecolor="white",
                linewidth=0.7,
                hatch=hatch,
                label=label,
                zorder=3,
            )
            ax.errorbar(
                xpos,
                y,
                yerr=np.vstack([y - lo, hi - y]),
                fmt="none",
                ecolor="#293331",
                elinewidth=1.0,
                capsize=2.5,
                capthick=1.0,
                zorder=5,
            )
            for bar, value in zip(bars, y):
                ypos = value + 0.012 if value >= 0.5 else value - 0.014
                va = "bottom" if value >= 0.5 else "top"
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    ypos,
                    f"{value:.3f}",
                    ha="center",
                    va=va,
                    fontsize=8.2,
                    fontweight="bold",
                    color=color,
                    rotation=90,
                    zorder=6,
                )
        ax.axhline(0.5, color="#68716F", lw=1.1, ls=(0, (4, 3)), zorder=2)
        ax.axvspan(-0.52, 0.52, color="#E9F1F4", alpha=0.9, zorder=0)
        ax.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=16)
        ax.set_xticks(x)
        ax.set_xticklabels([DISPLAY[v] for v in VARIANTS], rotation=38, ha="right", fontsize=9.2)
        ax.set_xlim(-0.62, len(VARIANTS) - 0.38)
        ax.set_ylim(0.44, 0.93)
        ax.grid(axis="y", color="#D7DEDC", lw=0.75, alpha=0.9, zorder=1)
        ax.tick_params(axis="y", labelsize=10)
        ax.legend(loc="upper right", fontsize=9.5, ncol=1)
    axes[0].set_ylabel("Test AUROC", fontsize=12, fontweight="bold")
    fig.suptitle(
        "Feature groups differ in within-species performance and cross-species retention",
        fontsize=20,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.932,
        "Bars originate at the random baseline (AUROC = 0.5); whiskers show 95% CIs from 1,000 evaluation-genome 50-kb block bootstraps.",
        ha="center",
        va="center",
        fontsize=11,
        color="#52605D",
    )
    fig.text(
        0.5,
        0.025,
        "Within-species bars measure predictive capacity; zero-shot bars measure how much of that signal transfers to the other species. RF, seed 42.",
        ha="center",
        va="center",
        fontsize=10.5,
        color="#52605D",
    )
    fig.subplots_adjust(left=0.065, right=0.985, top=0.86, bottom=0.23, wspace=0.10)
    fig.savefig(output, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if ROOT.resolve() not in FINAL.resolve().parents:
        raise RuntimeError("Final output leaves approved result root")
    if FINAL.exists():
        raise FileExistsError(FINAL)
    work = ROOT / f"summary_auroc_v1.work_{os.environ.get('SLURM_JOB_ID', 'manual')}"
    if work.exists():
        raise FileExistsError(work)
    work.mkdir(parents=True)

    source_data, bootstraps = build_source_data()
    summary = transfer_summary(source_data)
    atomic_tsv(source_data, work / "source_data_auroc.tsv")
    atomic_tsv(bootstraps, work / "block_bootstrap_auroc_replicates.tsv")
    atomic_tsv(summary, work / "transfer_gap_and_retention.tsv")
    plot_figure(source_data, work / "rf_feature_group_within_vs_transfer_auroc_v1.png")
    atomic_json(
        {
            "status": "complete",
            "analysis": "bidirectional RF within-species versus zero-shot transfer by 11 feature groups",
            "model": "RF",
            "rf_seed": 42,
            "metric": "AUROC",
            "directions": list(DIRECTIONS),
            "variants": list(VARIANTS),
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed_base": BOOTSTRAP_SEED,
            "bootstrap_unit": "evaluation-genome 50-kb genomic block",
            "target_use": "zero-shot evaluation only",
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "python": sys.version,
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "sklearn_version": sklearn.__version__,
            "matplotlib_version": mpl.__version__,
        },
        work / "run_manifest.json",
    )
    files = sorted(path for path in work.iterdir() if path.is_file())
    atomic_tsv(
        pd.DataFrame(
            [
                {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for path in files
            ]
        ),
        work / "output_manifest.tsv",
    )
    (work / "PLOT_COMPLETE").write_text("PASS\n")
    os.replace(work, FINAL)
    print(source_data.to_string(index=False), flush=True)
    print(f"SUMMARY_COMPLETE={FINAL}", flush=True)


if __name__ == "__main__":
    main()
