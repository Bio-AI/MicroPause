#!/usr/bin/env python3
"""Render the versioned CNN within/cross-species matrix figure from frozen metrics."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ANALYSIS_ROOT = Path(
    "/data/szhao_data/03_Bacterial/species/bsubtilis/results/"
    "cross_species_prediction/cnn_within_cross_matrix_mean_score_v1"
)
METRICS_PATH = ANALYSIS_ROOT / "cnn_performance_matrix_metrics.tsv"
FIGURE_ROOT = ANALYSIS_ROOT / "figures"
FINAL_OUTDIR = FIGURE_ROOT / "matrix_v2"
SPECIES_ORDER = ("ecoli", "bsubtilis")
SPECIES_LABEL = {"ecoli": "E. coli", "bsubtilis": "B. subtilis"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_tsv(frame: pd.DataFrame, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, sep="\t", index=False)
    os.replace(temp, path)


def atomic_json(payload: dict, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def validate_metrics(metrics: pd.DataFrame) -> None:
    required = {
        "train_species",
        "test_species",
        "evaluation_type",
        "aggregation",
        "n",
        "positive",
        "prevalence",
        "auroc",
        "auprc",
    }
    missing = required.difference(metrics.columns)
    if missing:
        raise RuntimeError(f"Metrics missing columns: {sorted(missing)}")
    if len(metrics) != 4:
        raise RuntimeError(f"Expected four matrix rows, found {len(metrics)}")
    expected_cells = {(train, test) for test in SPECIES_ORDER for train in SPECIES_ORDER}
    observed_cells = set(zip(metrics["train_species"], metrics["test_species"]))
    if observed_cells != expected_cells:
        raise RuntimeError(f"Unexpected matrix cells: {sorted(observed_cells)}")
    if set(metrics["aggregation"]) != {"mean_score_seeds42_1_2"}:
        raise RuntimeError("All cells must use the same mean-score ensemble")
    if not np.all(np.isfinite(metrics[["auroc", "auprc"]].to_numpy(dtype=float))):
        raise RuntimeError("Non-finite metric detected")
    expected_type = np.where(
        metrics["train_species"].to_numpy() == metrics["test_species"].to_numpy(),
        "within_species",
        "zero_shot_transfer",
    )
    if not np.array_equal(metrics["evaluation_type"].to_numpy(), expected_type):
        raise RuntimeError("Evaluation-type labels do not match matrix diagonal")


def metric_matrix(metrics: pd.DataFrame, metric: str) -> np.ndarray:
    values = np.zeros((2, 2), dtype=float)
    for row_index, test_species in enumerate(SPECIES_ORDER):
        for column_index, train_species in enumerate(SPECIES_ORDER):
            row = metrics.loc[
                (metrics["train_species"] == train_species)
                & (metrics["test_species"] == test_species)
            ]
            if len(row) != 1:
                raise RuntimeError(
                    f"Missing/duplicate cell: train={train_species}, test={test_species}"
                )
            values[row_index, column_index] = float(row.iloc[0][metric])
    return values


def draw_figure(metrics: pd.DataFrame, output_dir: Path, profile: str) -> list[Path]:
    ppt = profile == "ppt"
    figsize = (12.0, 6.4) if ppt else (7.2, 4.4)
    base_font = 14.0 if ppt else 8.2
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": base_font,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fig.subplots_adjust(left=0.085, right=0.895, bottom=0.235, top=0.765, wspace=0.34)

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "pausing_blue", ("#EEF4F8", "#AFCBDD", "#5A99BF", "#1D5D88")
    )
    norm = mcolors.Normalize(vmin=0.50, vmax=0.90)
    image = None
    for panel, (ax, metric, title) in enumerate(
        zip(axes, ("auroc", "auprc"), ("AUROC", "AUPRC"))
    ):
        matrix = metric_matrix(metrics, metric)
        image = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="equal")
        ax.set_xticks((0, 1), [SPECIES_LABEL[key] for key in SPECIES_ORDER])
        ax.set_yticks((0, 1), [SPECIES_LABEL[key] for key in SPECIES_ORDER])
        ax.set_xlabel("Training species", labelpad=9, fontweight="bold")
        ax.set_ylabel("Test species", labelpad=11, fontweight="bold")
        ax.tick_params(length=0, pad=6)
        ax.set_title(
            f"{chr(97 + panel)}   {title}",
            loc="left",
            pad=12,
            fontsize=base_font + (3.0 if ppt else 2.0),
            fontweight="bold",
        )
        for spine in ax.spines.values():
            spine.set_visible(False)

        for row_index in range(2):
            for column_index in range(2):
                value = matrix[row_index, column_index]
                rgba = cmap(norm(value))
                luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                text_color = "white" if luminance < 0.56 else "#15221F"
                ax.text(
                    column_index,
                    row_index,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=base_font + (8.0 if ppt else 5.0),
                    fontweight="bold",
                )
                within = row_index == column_index
                ax.add_patch(
                    plt.Rectangle(
                        (column_index - 0.49, row_index - 0.49),
                        0.98,
                        0.98,
                        fill=False,
                        edgecolor="#183A50" if within else "white",
                        linewidth=2.3 if within else 1.5,
                        linestyle="-" if within else (0, (3, 2)),
                    )
                )

    assert image is not None
    colorbar_axis = fig.add_axes([0.915, 0.285, 0.017, 0.405])
    colorbar = fig.colorbar(image, cax=colorbar_axis)
    colorbar.set_label("Target-Test performance", rotation=90, labelpad=10)
    colorbar.set_ticks((0.50, 0.60, 0.70, 0.80, 0.90))

    fig.suptitle(
        "CNN prediction is strongest within species, with asymmetric transfer",
        x=0.085,
        y=0.955,
        ha="left",
        fontsize=base_font + (6.0 if ppt else 4.0),
        fontweight="bold",
        color="#17201E",
    )
    footer_size = base_font - (2.0 if ppt else 1.0)
    fig.text(
        0.085,
        0.090,
        "Solid outline: within species; dashed outline: zero-shot transfer. "
        "CNN scores were averaged across seeds 42, 1 and 2 before evaluation.",
        ha="left",
        fontsize=footer_size,
        color="#4D5956",
    )
    fig.text(
        0.085,
        0.045,
        "Frozen Test sets; block50kb + strict500. Random baselines: AUROC 0.5; "
        "AUPRC 0.496 (E. coli) and 0.516 (B. subtilis).",
        ha="left",
        fontsize=footer_size,
        color="#4D5956",
    )

    stem = output_dir / f"cnn_within_cross_performance_matrix_{profile}_v2"
    outputs: list[Path] = []
    for suffix, dpi in (("svg", 300), ("pdf", 300), ("png", 300), ("tiff", 600)):
        path = stem.with_suffix(f".{suffix}")
        kwargs = {"pil_kwargs": {"compression": "tiff_lzw"}} if suffix == "tiff" else {}
        fig.savefig(path, dpi=dpi, facecolor="white", **kwargs)
        outputs.append(path)
    plt.close(fig)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--final-outdir", required=True, type=Path)
    args = parser.parse_args()
    workdir = args.workdir.resolve()
    final_outdir = args.final_outdir.resolve()

    if not (ANALYSIS_ROOT / "RESULT_COMPLETE").is_file():
        raise RuntimeError("Source analysis lacks RESULT_COMPLETE")
    if final_outdir != FINAL_OUTDIR.resolve():
        raise RuntimeError("Unexpected final output directory")
    if workdir.parent != FIGURE_ROOT.resolve() or final_outdir.parent != FIGURE_ROOT.resolve():
        raise RuntimeError("Figure output leaves approved versioned figure root")
    if not workdir.name.startswith(final_outdir.name + ".work_"):
        raise RuntimeError("Unexpected work directory name")
    if workdir.exists() or final_outdir.exists():
        raise FileExistsError("Refusing to overwrite work/final output")
    workdir.mkdir(parents=True)

    metrics = pd.read_csv(METRICS_PATH, sep="\t")
    validate_metrics(metrics)
    outputs: list[Path] = []
    for profile in ("manuscript", "ppt"):
        outputs.extend(draw_figure(metrics, workdir, profile))
    atomic_tsv(
        metrics.sort_values(["test_species", "train_species"]),
        workdir / "source_data_cnn_matrix_v2.tsv",
    )
    atomic_json(
        {
            "status": "complete",
            "figure": "cnn_within_cross_performance_matrix_v2",
            "source_analysis": str(ANALYSIS_ROOT),
            "source_metrics": str(METRICS_PATH),
            "source_metrics_sha256": sha256_file(METRICS_PATH),
            "aggregation": "mean_score_seeds42_1_2",
            "split": "frozen_test_block50kb_strict500",
            "profiles": ["manuscript", "ppt"],
            "outputs": [path.name for path in outputs],
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        workdir / "figure_manifest.json",
    )
    (workdir / "PLOT_COMPLETE").write_text("complete\n")
    os.replace(workdir, final_outdir)
    print(metrics.sort_values(["test_species", "train_species"]).to_string(index=False))
    print(f"PLOT_DONE\t{final_outdir}")


if __name__ == "__main__":
    main()
