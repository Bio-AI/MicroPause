#!/usr/bin/env python
# Required Conda environment: ai
#SBATCH --job-name=fig3b
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=workflow/13_figure3_micropause_interpretation/90_manuscript_figures/00_logs/06_plot_figure3b_%j.log
#SBATCH --open-mode=truncate

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib as mpl
mpl.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.colors import (
    LinearSegmentedColormap,
    AsinhNorm
)

from matplotlib.font_manager import findfont
from matplotlib.patches import Rectangle


# ============================================================
# 1. Configuration
# ============================================================

ROOT = (Path(__file__).resolve().parents[2] / '13_figure3_micropause_interpretation')

RESULTS = ROOT / "02_deepshap_results"

INPUT = (
    RESULTS
    / "01_summary"
    / "figure3b_nucleotide_contribution.tsv"
)

OUT = ROOT / "90_manuscript_figures"

SPECIES = ["ecoli", "bsub"]

NAMES = {
    "ecoli": "E. coli",
    "bsub": "B. subtilis"
}

BASES = ["A", "C", "G", "T"]

FULL_POSITIONS = np.r_[
    np.arange(-51, 0),
    np.arange(1, 51)
]

CORE_POSITIONS = np.r_[
    np.arange(-15, 0),
    np.arange(1, 16)
]

EXPECTED_COUNTS = {
    "ecoli": 28588,
    "bsub": 8268
}

NEGATIVE_COLOR = "#3C5488"
ZERO_COLOR = "#FFFFFF"
POSITIVE_COLOR = "#E64B35"


# ============================================================
# 2. Load and validate plotting data
# ============================================================

def load_data():

    df = pd.read_csv(INPUT, sep="\t")

    assert len(df) == 2424

    assert not df.duplicated([
        "species", "group",
        "position", "nucleotide"
    ]).any()

    assert set(df["species"]) == set(SPECIES)

    assert set(df["group"]) == {
        "all", "pause", "nonpause"
    }

    assert set(df["nucleotide"]) == set(BASES)

    df = df.loc[
        df["group"].eq("all")
    ].copy()

    assert len(df) == 808

    assert df["n_seeds"].eq(3).all()

    assert df["n_observed"].ge(0).all()

    observed = df["n_observed"].gt(0)

    assert df.loc[
        observed, "n_valid_seeds"
    ].eq(3).all()

    assert np.isfinite(
        df.loc[observed, "contribution_mean"]
    ).all()

    assert df.loc[
        ~observed, "contribution_mean"
    ].isna().all()

    matrices = {}

    for species in SPECIES:

        part = df.loc[
            df["species"].eq(species)
        ].copy()

        assert len(part) == 404

        np.testing.assert_array_equal(
            np.sort(part["position"].unique()),
            FULL_POSITIONS
        )

        counts = part.groupby(
            "position"
        )["n_observed"].sum()

        assert counts.eq(
            EXPECTED_COUNTS[species]
        ).all()

        # Replay the three-seed mean and SD.

        frames = []

        for seed in [1, 2, 3]:

            path = (
                RESULTS
                / f"{species}_seed{seed}"
                / "nucleotide_contribution.tsv"
            )

            sub = pd.read_csv(
                path, sep="\t"
            )

            sub = sub.loc[
                sub["group"].eq("all")
            ].copy()

            assert len(sub) == 404

            sub["seed"] = seed

            frames.append(sub)

        replay = (
            pd.concat(frames, ignore_index=True)
            .groupby(
                ["position", "nucleotide"],
                as_index=False
            )
            .agg(
                replay_mean=(
                    "mean_signed_contribution",
                    "mean"
                ),
                replay_SD=(
                    "mean_signed_contribution",
                    "std"
                ),
                replay_count=(
                    "n_observed", "first"
                )
            )
        )

        merged = part.merge(
            replay,
            on=["position", "nucleotide"],
            validate="one_to_one"
        )

        assert len(merged) == 404

        np.testing.assert_allclose(
            merged["contribution_mean"],
            merged["replay_mean"],
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True
        )

        np.testing.assert_allclose(
            merged["contribution_SD"],
            merged["replay_SD"],
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True
        )

        np.testing.assert_array_equal(
            merged["n_observed"],
            merged["replay_count"]
        )

        matrix = part.pivot(
            index="nucleotide",
            columns="position",
            values="contribution_mean"
        ).reindex(
            index=BASES,
            columns=FULL_POSITIONS
        )

        assert matrix.shape == (4, 101)

        matrices[species] = matrix

        print(f"\n===== {species} =====")

        print("Test sequences:",
              EXPECTED_COUNTS[species])

        print("Matrix shape:", matrix.shape)

        print("Minimum:",
              np.nanmin(matrix.to_numpy()))

        print("Maximum:",
              np.nanmax(matrix.to_numpy()))

        print("Missing cells:",
              matrix.isna().sum().sum())

        print("Seed summary replay: PASS")

        print("\nKey nucleotide contributions:")

        print(
            matrix.loc[
                :,
                [-10, -9, -8, -3, -2, -1, 1]
            ].round(6).to_string()
        )

    print("\nInput QC: PASS")

    return matrices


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
# 4. Shared numerical color scale
# ============================================================

def make_color_scale(matrices):

    max_abs = max(
        np.nanmax(np.abs(matrix.to_numpy()))
        for matrix in matrices.values()
    )

    assert np.isfinite(max_abs)
    assert max_abs > 0

    # Round upwards to the nearest 0.5.
    # No clipping or independent normalization.

    limit = np.ceil(max_abs / 0.5) * 0.5

    cmap = LinearSegmentedColormap.from_list(
        "NPG_contribution",
        [
            NEGATIVE_COLOR,
            ZERO_COLOR,
            POSITIVE_COLOR
        ],
        N=257
    )

    # Missing contribution estimates are gray,
    # not zero (white).

    cmap.set_bad("#D9D9D9")

    norm = AsinhNorm(
        linear_width=0.2,
        vmin=-limit,
        vmax=limit,
        clip=False
    )

    print("\n===== Shared color scale =====")

    print("Maximum absolute contribution:", max_abs)
    print("Color minimum:", -limit)
    print("Color center: 0")
    print("Color maximum:", limit)
    print("Clipping: NONE")
    print("Color normalization: AsinhNorm")
    print("Linear width: 0.2")

    return cmap, norm, limit


# ============================================================
# 5. Heatmap plotting
# ============================================================

def plot_heatmaps(
    matrices,
    positions,
    cmap,
    norm,
    limit,
    output,
    full=False
):

    fig, axes = plt.subplots(
        2, 1,
        figsize=(
            170 / 25.4,
            72 / 25.4
        )
    )

    n_positions = len(positions)

    position_index = {
        int(p): i
        for i, p in enumerate(positions)
    }

    if full:

        ticks = [
            -51, -25, -15,
            -1, 15, 25, 50
        ]

    else:

        ticks = [
            -15, -10, -5,
            -1, 1, 5, 10, 15
        ]

    tick_labels = [
        f"−{abs(p)}" if p < 0
        else f"+{p}"
        for p in ticks
    ]

    for ax, species in zip(
        axes, SPECIES
    ):

        matrix = matrices[species].loc[
            BASES, positions
        ].to_numpy()

        assert matrix.shape == (
            4, n_positions
        )

        mesh = ax.pcolormesh(
            np.arange(n_positions + 1) - 0.5,
            np.arange(5) - 0.5,
            np.ma.masked_invalid(matrix),
            cmap=cmap,
            norm=norm,

            edgecolors=(
                "none" if full else "#FFFFFF"
            ),

            linewidth=(
                0 if full else 0.25
            ),

            shading="flat",
            rasterized=False
        )

        # A, C, G, T from top to bottom.

        ax.set_ylim(3.5, -0.5)

        ax.set_xlim(
            -0.5,
            n_positions - 0.5
        )

        ax.set_yticks(np.arange(4))

        ax.set_yticklabels(BASES)

        ax.set_title(
            NAMES[species],
            fontstyle="italic",
            pad=4
        )

        # Boundary between -1 and +1.
        # These are adjacent nucleotides.

        boundary = (
            position_index[-1] + 0.5
        )

        ax.axvline(
            boundary,
            color="#777777",
            linestyle=(0, (3, 3)),
            linewidth=0.65,
            zorder=3
        )

        # Mark the exact 30-position core
        # only in the full-length heatmap.

        if full:

            left = (
                position_index[-15] - 0.5
            )

            rect = Rectangle(
                (left, -0.5),
                width=30,
                height=4,
                fill=False,
                edgecolor="#333333",
                linewidth=0.8,
                linestyle=(0, (4, 2)),
                clip_on=False,
                zorder=4
            )

            ax.add_patch(rect)

        for spine in ax.spines.values():

            spine.set_color("#666666")
            spine.set_linewidth(0.5)

        ax.tick_params(
            axis="y",
            length=0,
            pad=4
        )

        ax.set_xticks([
            position_index[p]
            for p in ticks
        ])

        ax.set_xticklabels(tick_labels)

    # Show x-axis labels only once.

    axes[0].tick_params(
        axis="x",
        bottom=False,
        labelbottom=False
    )

    axes[1].tick_params(
        axis="x",
        direction="out",
        length=2.5,
        pad=3
    )

    axes[1].set_xlabel(
        "Position relative to pause site (nt)",
        labelpad=5
    )

    fig.subplots_adjust(
        left=0.07,
        right=0.985,
        top=0.90,
        bottom=0.32,
        hspace=0.52
    )

    # Shared horizontal colorbar.

    cax = fig.add_axes([
        0.34, 0.125, 0.32, 0.035
    ])

    cbar = fig.colorbar(
        mesh,
        cax=cax,
        orientation="horizontal",
        ticks=[
            -limit,
            -limit / 2,
            -limit / 4,
            0,
            limit / 4,
            limit / 2,
            limit
        ]
    )

    cbar.ax.xaxis.set_major_formatter(
        mpl.ticker.StrMethodFormatter("{x:g}")
    )

    cbar.set_label(
        "Mean contribution (logit)",
        fontsize=8,
        labelpad=3
    )

    cbar.ax.tick_params(
        labelsize=8,
        length=2.5,
        width=0.6,
        pad=2
    )

    cbar.outline.set_linewidth(0.5)

    if cbar.solids is not None:
        cbar.solids.set_rasterized(False)
        cbar.solids.set_edgecolor("face")

    # No panel letter.
    # No cell-value annotations.
    # Vector PDF only.

    fig.savefig(
        output,
        format="pdf",
        facecolor="white"
    )

    plt.close(fig)

    assert output.is_file()
    assert output.stat().st_size > 0

    print("\nOutput:", output)
    print("Positions:", n_positions)
    print("Heatmap shape per species:",
          (4, n_positions))
    print("Bytes:", output.stat().st_size)


# ============================================================
# 6. Main
# ============================================================

def main():

    matrices = load_data()

    font_path = set_style()

    cmap, norm, limit = make_color_scale(
        matrices
    )

    plot_heatmaps(
        matrices=matrices,
        positions=CORE_POSITIONS,
        cmap=cmap,
        norm=norm,
        limit=limit,
        output=OUT / "Figure_3B.pdf",
        full=False
    )

    plot_heatmaps(
        matrices=matrices,
        positions=FULL_POSITIONS,
        cmap=cmap,
        norm=norm,
        limit=limit,
        output=OUT / "Supplementary_Figure_3B_full101bp.pdf",
        full=True
    )

    print("\n===== Final Figure 3B QC =====")

    print("Font:", font_path)
    print("Figure size: 170 x 72 mm each")
    print("Species: 2")
    print("Seeds per species: 3")
    print("Sample group: all")
    print("Main figure positions: 30")
    print("Supplementary positions: 101")
    print("Nucleotide order: A C G T")
    print("Shared numerical color scale: YES")
    print("Color range:", -limit, limit)
    print("Independent normalization: NONE")
    print("Color normalization: AsinhNorm")
    print("Linear width: 0.2")
    print("Color clipping: NONE")
    print("Panel letters: NONE")
    print("Format: vector PDF")
    print("No attribution recalculation performed.")
    print("No TF-MoDISco analysis performed.")

    print("FIGURE 3B PLOTTING PASS")


if __name__ == "__main__":

    main()
