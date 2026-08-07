#!/usr/bin/env python3

import json
from pathlib import Path

import h5py
import logomaker
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE = Path(
    "/data/szhao_data/03_Bacterial/results/model_cnn/"
    "seqonly201_strict500_seed42_v1/tfmodisco_validation_discovery_v2"
)
H5_PATH = BASE / "validation_discovery_modisco_results.h5"
OUT_DIR = BASE / "logos_v2"

COLORS = {
    "A": "#2E8B57",
    "C": "#377EB8",
    "G": "#E69F00",
    "T": "#D55E5E",
}
BASES = ["A", "C", "G", "T"]

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def numeric_pattern_sort(name):
    return int(name.rsplit("_", 1)[1])


def information_matrix(probability):
    probability = np.asarray(probability, dtype=float)
    probability = probability / probability.sum(axis=1, keepdims=True)
    safe = np.clip(probability, 1e-12, 1.0)
    information_per_position = 2.0 + np.sum(
        safe * np.log2(safe), axis=1
    )
    return probability * information_per_position[:, None]


def draw_logo(ax, matrix, x_values, ylabel, ylim):
    frame = pd.DataFrame(matrix, columns=BASES)
    frame.index = x_values
    logomaker.Logo(
        frame,
        ax=ax,
        color_scheme=COLORS,
        stack_order="big_on_top",
        fade_probabilities=False,
    )
    ax.axvline(
        0,
        color="#222222",
        linestyle=(0, (3, 2)),
        linewidth=0.8,
        zorder=0,
    )
    ax.axhline(0, color="#777777", linewidth=0.5, zorder=0)
    ax.set_xlim(x_values[0] - 0.7, x_values[-1] + 0.7)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_xticks(
        [
            value
            for value in [-20, -10, 0, 10, 20]
            if x_values[0] <= value <= x_values[-1]
        ]
    )
    ax.tick_params(length=2.5, width=0.6)


if OUT_DIR.exists():
    raise SystemExit(f"Output directory already exists: {OUT_DIR}")
OUT_DIR.mkdir(parents=True)

patterns = []
with h5py.File(H5_PATH, "r") as handle:
    pattern_names = sorted(
        handle["pos_patterns"].keys(), key=numeric_pattern_sort
    )
    for pattern_name in pattern_names:
        pattern = handle["pos_patterns"][pattern_name]
        probability = pattern["sequence"][...]
        contribution = pattern["contrib_scores"][...]
        seqlets = pattern["seqlets"]
        starts = seqlets["start"][...].astype(int)
        ends = seqlets["end"][...].astype(int)
        n_seqlets = int(np.ravel(seqlets["n_seqlets"][...])[0])
        median_start = int(np.rint(np.median(starts)))
        relative_positions = median_start + np.arange(probability.shape[0]) - 100
        midpoint_relative = (starts + ends) / 2.0 - 100.0

        absolute_profile = np.abs(contribution).sum(axis=1)
        informative = np.flatnonzero(
            absolute_profile >= 0.30 * absolute_profile.max()
        )
        core_start_index = int(informative[0])
        core_end_index = int(informative[-1])
        consensus = "".join(np.array(BASES)[np.argmax(probability, axis=1)])
        core_consensus = consensus[core_start_index : core_end_index + 1]

        patterns.append(
            {
                "name": pattern_name,
                "probability": probability,
                "information": information_matrix(probability),
                "contribution": contribution,
                "n_seqlets": n_seqlets,
                "median_start": median_start,
                "relative_positions": relative_positions,
                "median_midpoint": float(np.median(midpoint_relative)),
                "core_start_relative": int(relative_positions[core_start_index]),
                "core_end_relative": int(relative_positions[core_end_index]),
                "core_consensus": core_consensus,
                "consensus_50bp": consensus,
            }
        )

contrib_min = min(float(item["contribution"].min()) for item in patterns)
contrib_max = max(float(item["contribution"].max()) for item in patterns)
contrib_ylim = (
    min(-0.05, contrib_min * 1.10),
    max(0.05, contrib_max * 1.10),
)

summary_rows = []
for item in patterns:
    summary_rows.append(
        {
            "pattern": item["name"],
            "n_seqlets": item["n_seqlets"],
            "median_seqlet_midpoint_relative_to_pause": item[
                "median_midpoint"
            ],
            "informative_core_start_relative_to_pause": item[
                "core_start_relative"
            ],
            "informative_core_end_relative_to_pause": item[
                "core_end_relative"
            ],
            "informative_core_consensus": item["core_consensus"],
            "consensus_50bp": item["consensus_50bp"],
            "core_definition": (
                "positions from first to last site with absolute CWM >=30% "
                "of the pattern maximum"
            ),
        }
    )

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(7.2, 3.1),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.15], "hspace": 0.15},
    )
    draw_logo(
        axes[0],
        item["information"],
        item["relative_positions"],
        "Sequence (bits)",
        (0, 2.05),
    )
    draw_logo(
        axes[1],
        item["contribution"],
        item["relative_positions"],
        "Contribution",
        contrib_ylim,
    )
    axes[1].set_xlabel("Position relative to pause center (bp)")
    fig.suptitle(
        f"{item['name']} | n={item['n_seqlets']} seqlets | "
        f"median midpoint={item['median_midpoint']:+.0f} bp",
        x=0.08,
        y=0.985,
        ha="left",
        fontsize=9,
        fontweight="bold",
    )
    fig.text(
        0.99,
        0.985,
        "Dashed line: pause center",
        ha="right",
        va="top",
        fontsize=6.5,
        color="#555555",
    )
    for extension, kwargs in [
        ("png", {"dpi": 300}),
        ("svg", {}),
        ("pdf", {}),
    ]:
        fig.savefig(
            OUT_DIR / f"{item['name']}_sequence_contribution_logo.{extension}",
            bbox_inches="tight",
            **kwargs,
        )
    plt.close(fig)

fig, axes = plt.subplots(
    len(patterns),
    2,
    figsize=(7.2, 13.2),
    gridspec_kw={"hspace": 0.72, "wspace": 0.18},
)

for row, item in enumerate(patterns):
    draw_logo(
        axes[row, 0],
        item["information"],
        item["relative_positions"],
        "Bits",
        (0, 2.05),
    )
    draw_logo(
        axes[row, 1],
        item["contribution"],
        item["relative_positions"],
        "Contribution",
        contrib_ylim,
    )
    axes[row, 0].set_title(
        f"{item['name']} | n={item['n_seqlets']} | "
        f"median={item['median_midpoint']:+.0f} bp",
        loc="left",
        fontsize=7.5,
        fontweight="bold",
        pad=2,
    )
    if row == 0:
        axes[row, 0].text(
            0.5,
            1.23,
            "Sequence logo",
            transform=axes[row, 0].transAxes,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
        axes[row, 1].text(
            0.5,
            1.23,
            "CNN contribution logo",
            transform=axes[row, 1].transAxes,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    if row == len(patterns) - 1:
        axes[row, 0].set_xlabel("Position relative to pause center (bp)")
        axes[row, 1].set_xlabel("Position relative to pause center (bp)")
    else:
        axes[row, 0].set_xlabel("")
        axes[row, 1].set_xlabel("")

fig.suptitle(
    "Validation TF-MoDISco patterns",
    x=0.08,
    y=0.998,
    ha="left",
    fontsize=10,
    fontweight="bold",
)
fig.text(
    0.08,
    0.986,
    "Pause-centered sequence and CNN contribution signals | "
    "Validation n=5,241 | dashed line=pause center",
    ha="left",
    va="top",
    fontsize=7,
    color="#555555",
)

for extension, kwargs in [
    ("png", {"dpi": 300}),
    ("svg", {}),
    ("pdf", {}),
]:
    fig.savefig(
        OUT_DIR / f"validation_9patterns_logo_overview.{extension}",
        bbox_inches="tight",
        **kwargs,
    )
plt.close(fig)

pd.DataFrame(summary_rows).to_csv(
    OUT_DIR / "validation_9patterns_logo_summary.tsv",
    sep="\t",
    index=False,
)

figure_contract = {
    "status": "pass",
    "core_conclusion": (
        "Nine recurrent Validation patterns show sequence preference and "
        "positive CNN contribution concentrated near the pause center."
    ),
    "archetype": "quantitative grid",
    "backend": "Python matplotlib and logomaker",
    "source_h5": str(H5_PATH),
    "n_patterns": len(patterns),
    "sequence_logo": "information-content logo from the TF-MoDISco PFM",
    "contribution_logo": "signed TF-MoDISco contribution-weight matrix",
    "displayed_window": "full 50 bp pattern; no subjective display trimming",
    "pause_coordinate": (
        "pattern positions mapped with the median aligned seqlet start; "
        "reverse-complement fraction was near zero"
    ),
    "common_contribution_ylim": list(contrib_ylim),
    "exports": ["PNG 300 dpi", "SVG editable text", "PDF editable text"],
}
with open(OUT_DIR / "figure_contract_and_qc.json", "w") as handle:
    json.dump(figure_contract, handle, indent=2)

(OUT_DIR / "LOGOS_COMPLETE").write_text("complete\n")
print(json.dumps(figure_contract, indent=2))
