#!/usr/bin/env python3
"""Figure 5A: Site-level outcomes of cross-species prediction."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ============================================================
# 1. Paths
# ============================================================

ROOT = (Path(__file__).resolve().parents[2] / '15_figure5_transferability')

INPUT = (
    ROOT / "01_site_classification"
    / "transfer_group_summary.tsv"
)

OUTPUT = (
    ROOT / "90_manuscript_figures"
    / "Figure_5A_site_classification.pdf"
)

SPECIES = ["ecoli", "bsub"]
GROUPS = ["I", "II", "III", "IV"]

EXPECTED = {
    "ecoli": 14294,
    "bsub": 4134,
}

COLORS = {
    "I": "#00A087",
    "II": "#E64B35",
    "III": "#8491B4",
    "IV": "#B3B3B3",
}

GROUP_NAMES = {
    "I": "Both correct",
    "II": "Within-only correct",
    "III": "Cross-only correct",
    "IV": "Both incorrect",
}

SPECIES_LABELS = [
    r"$\it{E.\ coli}$",
    r"$\it{B.\ subtilis}$",
]

# ============================================================
# 2. Publication style
# ============================================================

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.linewidth": 0.8,
    "axes.grid": False,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "legend.fontsize": 8.5,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

# ============================================================
# 3. Load and check existing results
# ============================================================

df = pd.read_csv(INPUT, sep="\t")

assert len(df) == 16

assert not df.duplicated([
    "target_species", "label", "group"
]).any()

assert df["n_sites"].sum() == 36856

expected_keys = {
    (species, label, group)
    for species in SPECIES
    for label in (1, 0)
    for group in GROUPS
}

observed_keys = set(
    df[["target_species", "label", "group"]]
    .itertuples(index=False, name=None)
)

assert observed_keys == expected_keys

for species in SPECIES:
    for label in (1, 0):

        sub = df.loc[
            df["target_species"].eq(species)
            & df["label"].eq(label)
        ]

        assert len(sub) == 4
        assert sub["n_sites"].ge(0).all()
        assert sub["n_sites"].sum() == EXPECTED[species]

        assert sub["total_class_sites"].eq(
            EXPECTED[species]
        ).all()

        recalculated = (
            100 * sub["n_sites"]
            / EXPECTED[species]
        )

        assert np.allclose(
            recalculated,
            sub["percentage"],
            atol=1e-8,
            rtol=0,
        )

        assert np.isclose(
            recalculated.sum(), 100
        )

print("DATA QC: PASS")

# ============================================================
# 4. Plot two 100% stacked bar charts
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(6.6, 3.8),
    sharey=True,
)

x = np.arange(2)

for ax, label, title in zip(
    axes,
    (1, 0),
    ("Pause sites", "Non-pause sites"),
):

    sub = df.loc[
        df["label"].eq(label)
    ]

    table = (
        sub.pivot(
            index="target_species",
            columns="group",
            values="n_sites",
        )
        .reindex(
            index=SPECIES,
            columns=GROUPS,
        )
    )

    percentages = (
        table.div(table.sum(axis=1), axis=0)
        * 100
    )

    bottom = np.zeros(2)

    for group in GROUPS:

        values = percentages[group].to_numpy()

        ax.bar(
            x,
            values,
            bottom=bottom,
            width=0.57,
            color=COLORS[group],
            edgecolor="white",
            linewidth=0.6,
        )

        # Highlight the two main analytical groups.
        # All four groups remain visible.
        if group in ("I", "II"):

            for i, value in enumerate(values):

                ax.text(
                    x[i],
                    bottom[i] + value / 2,
                    f"{value:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="#161616",
                )

        bottom += values

    assert np.allclose(bottom, 100)

    ax.set_title(
        title,
        pad=8,
        fontweight="bold",
    )

    ax.set_xticks(
        x,
        SPECIES_LABELS,
    )

    ax.set_xlim(-0.65, 1.65)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])

    ax.tick_params(
        axis="x",
        length=0,
        pad=5,
    )

    ax.tick_params(
        axis="y",
        labelleft=True,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)

    print(f"\n===== {title} (%) =====")
    print(percentages.round(4).to_string())

# ============================================================
# 5. Shared axis labels and legend
# ============================================================

axes[0].set_ylabel(
    "Proportion of sites (%)"
)

fig.supxlabel(
    "Test species",
    x=0.55,
    y=0.19,
    fontsize=10,
)

handles = [
    Patch(
        facecolor=COLORS[group],
        edgecolor="none",
        label=GROUP_NAMES[group],
    )
    for group in GROUPS
]

# Matplotlib arranges multi-column legends column-wise.
# This order displays I and II on the first row.
handles = [
    handles[i] for i in [0, 2, 1, 3]
]

fig.legend(
    handles=handles,
    loc="lower center",
    bbox_to_anchor=(0.55, 0.025),
    ncol=2,
    frameon=False,
    handlelength=1.3,
    handletextpad=0.6,
    columnspacing=2.0,
    labelspacing=0.6,
)

fig.subplots_adjust(
    left=0.11,
    right=0.98,
    top=0.91,
    bottom=0.31,
    wspace=0.32,
)

# ============================================================
# 6. Save vector PDF
# ============================================================

Path(OUTPUT).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(
    OUTPUT,
    format="pdf",
    bbox_inches="tight",
    pad_inches=0.05,
)

plt.close(fig)

print("\nFIGURE 5A: PASS")
print("Output:", OUTPUT)
