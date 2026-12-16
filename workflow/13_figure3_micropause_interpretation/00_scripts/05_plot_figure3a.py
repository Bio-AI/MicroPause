#!/usr/bin/env python
# Required Conda environment: ai
#SBATCH --job-name=fig3a
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=workflow/13_figure3_micropause_interpretation/90_manuscript_figures/00_logs/05_plot_figure3a_%j.log
#SBATCH --open-mode=truncate

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.font_manager import findfont


# ============================================================
# 1. Configuration
# ============================================================

ROOT = (Path(__file__).resolve().parents[2] / '13_figure3_micropause_interpretation')

INPUT = (
    ROOT
    / "02_deepshap_results"
    / "01_summary"
    / "figure3a_position_importance.tsv"
)

OUTPUT = (
    ROOT
    / "90_manuscript_figures"
    / "Figure_3A.pdf"
)

SPECIES_ORDER = [
    "ecoli",
    "bsub",
]

SPECIES_NAMES = {
    "ecoli": "E. coli",
    "bsub": "B. subtilis",
}

COLORS = {
    "ecoli": "#E64B35",
    "bsub": "#00A087",
}

EXPECTED_COUNTS = {
    "ecoli": 28588,
    "bsub": 8268,
}

EXPECTED_PLUS1 = {
    "ecoli": 0.526119,
    "bsub": 1.115710,
}

COORDINATES = np.r_[
    np.arange(-51, 0),
    np.arange(1, 51)
]


# ============================================================
# 2. Load and validate plotting data
# ============================================================

def load_data():

    df = pd.read_csv(
        INPUT,
        sep="\t"
    )

    assert len(df) == 606

    assert not df.duplicated([
        "species",
        "group",
        "position"
    ]).any()

    df = df.loc[
        df["group"].eq("all")
    ].copy()

    assert len(df) == 202

    assert set(df["species"]) == set(
        SPECIES_ORDER
    )

    assert df["n_seeds"].eq(3).all()

    assert np.isfinite(
        df["importance_mean"]
    ).all()

    assert np.isfinite(
        df["importance_SD"]
    ).all()

    assert df["importance_mean"].ge(0).all()

    assert df["importance_SD"].ge(0).all()

    print("===== Figure 3A plotting data =====")

    for species in SPECIES_ORDER:

        part = (
            df.loc[df["species"].eq(species)]
            .sort_values("position")
        )

        assert len(part) == 101

        np.testing.assert_array_equal(
            part["position"].to_numpy(),
            COORDINATES
        )

        assert part["n_sequences"].eq(
            EXPECTED_COUNTS[species]
        ).all()

        peak = part.loc[
            part["importance_mean"].idxmax()
        ]

        assert peak["position"] == 1

        assert np.isclose(
            peak["importance_mean"],
            EXPECTED_PLUS1[species],
            rtol=0,
            atol=2e-6
        )

        print()
        print("Species:", species)
        print("Positions:", len(part))
        print("Test sequences:", EXPECTED_COUNTS[species])
        print("Peak position:", int(peak["position"]))
        print("Peak importance:", peak["importance_mean"])
        print("Peak SD:", peak["importance_SD"])

    print("\nInput QC: PASS")
    print("Frozen importance replay: PASS")

    return df


# ============================================================
# 3. Publication style
# ============================================================

def set_style():

    font_path = findfont(
        "DejaVu Sans",
        fallback_to_default=False
    )

    mpl.rcParams.update({

        "font.family": "DejaVu Sans",
        "font.size": 8,

        "axes.labelsize": 9,
        "axes.titlesize": 9,

        "xtick.labelsize": 8,
        "ytick.labelsize": 8,

        "axes.linewidth": 0.8,

        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,

        "xtick.major.size": 3,
        "ytick.major.size": 3,

        "pdf.fonttype": 42,
        "ps.fonttype": 42,

        "mathtext.fontset": "dejavusans",

        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.facecolor": "white",

    })

    return font_path


# ============================================================
# 4. Plot positional importance
# ============================================================

def plot(df):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(
            170 / 25.4,
            58 / 25.4
        ),
        sharey=True
    )

    # Use contiguous sequence indices.
    # Position -1 and +1 are adjacent nucleotides.
    # There is no position 0.

    x = np.arange(101)

    tick_positions = [
        0,
        26,
        50,
        75,
        100
    ]

    tick_labels = [
        "−51",
        "−25",
        "−1",
        "+25",
        "+50"
    ]

    max_importance = df[
        "importance_mean"
    ].max()

    y_step = 0.3

    y_max = (
        np.ceil(
            max_importance * 1.05 / y_step
        )
        * y_step
    )

    y_ticks = np.arange(
        0,
        y_max + 1e-8,
        y_step
    )

    for ax, species in zip(
        axes,
        SPECIES_ORDER
    ):

        part = (
            df.loc[df["species"].eq(species)]
            .sort_values("position")
        )

        means = part[
            "importance_mean"
        ].to_numpy()

        # Mark the pause nucleotide (-1).
        ax.axvline(
            50,
            color="#999999",
            linestyle=(0, (3, 3)),
            linewidth=0.7,
            zorder=1
        )

        # Actual importance values.
        # No smoothing or interpolation.

        ax.plot(
            x,
            means,
            color=COLORS[species],
            linewidth=1.6,
            solid_capstyle="round",
            zorder=2
        )

        ax.set_title(
            SPECIES_NAMES[species],
            fontstyle="italic",
            pad=7
        )

        ax.set_xlim(-1, 101)

        ax.set_ylim(
            0,
            y_max
        )

        ax.set_xticks(
            tick_positions
        )

        ax.set_xticklabels(
            tick_labels
        )

        ax.set_yticks(
            y_ticks
        )

        ax.set_yticklabels([
            f"{v:.1f}"
            for v in y_ticks
        ])

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.tick_params(
            axis="both",
            direction="out",
            pad=3
        )

        ax.tick_params(
            axis="y",
            labelleft=True
        )

        ax.grid(False)

    axes[0].set_ylabel(
        "Mean |contribution|",
        labelpad=5
    )

    fig.supxlabel(
        "Position relative to pause site (nt)",
        fontsize=9,
        y=0.045
    )

    fig.subplots_adjust(
        left=0.095,
        right=0.985,
        bottom=0.25,
        top=0.86,
        wspace=0.25
    )

    # No panel letter.
    # No main title.
    # No legend.
    # No markers.
    # No SD ribbon.

    Path(OUTPUT).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUTPUT,
        format="pdf",
        facecolor="white"
    )

    plt.close(fig)

    print("\nY-axis range:", 0, y_max)


# ============================================================
# 5. Main
# ============================================================

def main():

    df = load_data()

    font_path = set_style()

    plot(df)

    assert OUTPUT.is_file()

    assert OUTPUT.stat().st_size > 0

    print("\n===== Figure 3A QC =====")

    print("Font:", font_path)

    print("Figure size: 170 x 58 mm")

    print("Species: 2")

    print("Positions per species: 101")

    print("Sample group: all")

    print("Seeds per species: 3")

    print("Contribution statistic: mean absolute position contribution")

    print("Output scale: logit")

    print("Shared y-axis: YES")

    print("Smoothing: NONE")

    print("SD ribbon: NONE")

    print("Panel letter: NONE")

    print("Format: vector PDF")

    print("Output:", OUTPUT)

    print("Bytes:", OUTPUT.stat().st_size)

    print("No attribution recalculation performed.")

    print("FIGURE 3A PLOTTING PASS")


if __name__ == "__main__":

    main()
