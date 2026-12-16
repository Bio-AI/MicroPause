#!/usr/bin/env python3
"""Figure 5B and supplementary nucleotide frequency difference heatmaps."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

# ============================================================
# 1. Paths and settings
# ============================================================

ROOT = (Path(__file__).resolve().parents[2] / '15_figure5_transferability')

INPUT = (
    ROOT / "02_sequence_comparison"
    / "figure5b_frequency_differences.tsv"
)

OUT = ROOT / "90_manuscript_figures"

MAIN_OUTPUT = (
    OUT / "Figure_5B_nucleotide_frequency_differences.pdf"
)

SUP_OUTPUT = (
    OUT / "Supplementary_nucleotide_frequency_differences.pdf"
)

SPECIES = ("ecoli", "bsub")

SPECIES_NAMES = {
    "ecoli": "E. coli",
    "bsub": "B. subtilis",
}

BASES = ["A", "C", "G", "T"]

FULL_POSITIONS = (
    list(range(-51, 0))
    + list(range(1, 51))
)

CORE_POSITIONS = (
    list(range(-15, 0))
    + list(range(1, 16))
)

assert len(FULL_POSITIONS) == 101
assert len(CORE_POSITIONS) == 30

# Unified color scale for all six heatmaps.
VMIN = -50
VMAX = 50

CMAP = LinearSegmentedColormap.from_list(
    "nucleotide_difference",
    [
        "#2166AC",
        "#FFFFFF",
        "#B2182B",
    ],
    N=257,
)

NORM = TwoSlopeNorm(
    vmin=VMIN,
    vcenter=0,
    vmax=VMAX,
)

# ============================================================
# 2. Publication style
# ============================================================

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "axes.linewidth": 0.6,
    "axes.grid": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 9,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3,
    "xtick.major.width": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": True,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

# ============================================================
# 3. Read existing frequency differences
# ============================================================

df = pd.read_csv(
    INPUT,
    sep="\t",
)

required = {
    "target_species",
    "position",
    "nucleotide",
    "pause_group_I_pct",
    "pause_group_II_pct",
    "delta_pause_pp",
    "background_group_I_pct",
    "background_group_II_pct",
    "delta_background_pp",
}

assert required.issubset(df.columns)

assert len(df) == 808

assert not df.duplicated([
    "target_species",
    "position",
    "nucleotide",
]).any()

expected_keys = {
    (species, position, base)
    for species in SPECIES
    for position in FULL_POSITIONS
    for base in BASES
}

observed_keys = set(
    df[[
        "target_species",
        "position",
        "nucleotide",
    ]].itertuples(
        index=False,
        name=None,
    )
)

assert observed_keys == expected_keys

numeric_columns = [
    "pause_group_I_pct",
    "pause_group_II_pct",
    "delta_pause_pp",
    "background_group_I_pct",
    "background_group_II_pct",
    "delta_background_pp",
]

assert np.isfinite(
    df[numeric_columns].to_numpy()
).all()

# Verify the direction of the existing differences.
assert np.allclose(
    df["pause_group_II_pct"]
    - df["pause_group_I_pct"],
    df["delta_pause_pp"],
    atol=1e-6,
    rtol=0,
)

assert np.allclose(
    df["background_group_II_pct"]
    - df["background_group_I_pct"],
    df["delta_background_pp"],
    atol=1e-6,
    rtol=0,
)

# Prevent silent color clipping.
for column in [
    "delta_pause_pp",
    "delta_background_pp",
]:

    maximum = df[column].abs().max()

    assert maximum <= VMAX, (
        f"{column}: absolute difference "
        f"{maximum:.6f} exceeds color limits"
    )

print("DATA QC: PASS")
print("Frequency difference records:", len(df))

# ============================================================
# 4. Prepare heatmap matrices
# ============================================================

matrices = {}

for species in SPECIES:

    sub = df.loc[
        df["target_species"].eq(species)
    ]

    for sample_type, column in [
        ("pause", "delta_pause_pp"),
        ("background", "delta_background_pp"),
    ]:

        matrix = sub.pivot(
            index="nucleotide",
            columns="position",
            values=column,
        ).reindex(
            index=BASES,
            columns=FULL_POSITIONS,
        )

        assert matrix.shape == (4, 101)

        assert np.isfinite(
            matrix.to_numpy()
        ).all()

        # A, C, G and T differences sum to zero
        # at every individual position.
        assert np.allclose(
            matrix.sum(axis=0),
            0,
            atol=1e-6,
            rtol=0,
        )

        matrices[
            (species, sample_type)
        ] = matrix

        print(
            f"{species:6s} "
            f"{sample_type:10s}: "
            f"shape={matrix.shape}; "
            f"min={matrix.to_numpy().min():.4f}; "
            f"max={matrix.to_numpy().max():.4f}"
        )

print("HEATMAP MATRIX QC: PASS")

# ============================================================
# 5. Shared heatmap function
# ============================================================

def draw_heatmap(
    ax,
    species,
    sample_type,
    positions,
    show_xticks=True,
    highlight_core=False,
):

    matrix = matrices[
        (species, sample_type)
    ].loc[:, positions]

    values = matrix.to_numpy()
    n_positions = len(positions)

    assert values.shape == (4, n_positions)

    # pcolormesh preserves individual heatmap cells
    # as vector elements in the PDF.
    mesh = ax.pcolormesh(
        np.arange(n_positions + 1),
        np.arange(5),
        values,
        cmap=CMAP,
        norm=NORM,
        shading="flat",
        edgecolors="none",
        linewidth=0,
        antialiased=False,
        rasterized=False,
    )

    ax.set_xlim(0, n_positions)

    # Display A, C, G, T from top to bottom.
    ax.set_ylim(4, 0)

    ax.set_yticks(
        np.arange(4) + 0.5,
        BASES,
    )

    ax.tick_params(
        axis="y",
        length=0,
        pad=4,
    )

    # The boundary lies between positions -1 and +1.
    boundary = positions.index(1)

    ax.axvline(
        boundary,
        color="#555555",
        linewidth=0.65,
        linestyle=(0, (3, 2)),
        zorder=5,
    )

    # Indicate the region shown in the main figure.
    if highlight_core:

        left = positions.index(-15)
        right = positions.index(15) + 1

        rect = Rectangle(
            (left, 0),
            right - left,
            4,
            fill=False,
            edgecolor="#555555",
            linewidth=0.65,
            linestyle=(0, (4, 3)),
            zorder=6,
            clip_on=False,
        )

        ax.add_patch(rect)

    if show_xticks:

        if n_positions == 30:

            tick_positions = [
                -15, -10, -5, -1,
                1, 5, 10, 15,
            ]

            tick_locations = [
                positions.index(p) + 0.5
                for p in tick_positions
            ]

            tick_labels = [
                f"+{p}" if p > 0 else str(p)
                for p in tick_positions
            ]

        else:

            # Avoid overlapping -1 and +1 labels
            # in the compressed 101-bp view.
            tick_positions = [
                -51, -30, -10,
                10, 30, 50,
            ]

            tick_locations = [
                positions.index(p) + 0.5
                for p in tick_positions
            ]

            tick_labels = [
                f"+{p}" if p > 0 else str(p)
                for p in tick_positions
            ]

            tick_locations.insert(3, boundary)
            tick_labels.insert(3, "-1/+1")

        ax.set_xticks(
            tick_locations,
            tick_labels,
        )

    else:

        ax.set_xticks([])

    ax.tick_params(
        axis="x",
        pad=3,
    )

    for spine in ax.spines.values():

        spine.set_visible(True)
        spine.set_color("#555555")
        spine.set_linewidth(0.55)

    ax.grid(False)

    return mesh


def add_colorbar(fig, mesh, rect):

    cax = fig.add_axes(rect)

    cb = fig.colorbar(
        mesh,
        cax=cax,
        orientation="horizontal",
        ticks=[-50, -25, 0, 25, 50],
    )

    cb.ax.set_xticklabels([
        "−50",
        "−25",
        "0",
        "+25",
        "+50",
    ])

    cb.set_label(
        "Δ nucleotide frequency (pp)",
        fontsize=9,
        labelpad=3,
    )

    cb.ax.tick_params(
        labelsize=8,
        length=2.5,
        width=0.6,
        pad=2,
    )

    cb.outline.set_linewidth(0.5)

    # Keep the colorbar in vector format as well.
    if cb.solids is not None:

        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor("face")

    return cb

# ============================================================
# 6. Figure 5B: pause sequences, 30 bp
# ============================================================

fig, axes = plt.subplots(
    2,
    1,
    figsize=(6.6, 3.25),
)

for i, species in enumerate(SPECIES):

    ax = axes[i]

    mesh = draw_heatmap(
        ax=ax,
        species=species,
        sample_type="pause",
        positions=CORE_POSITIONS,
        show_xticks=(i == 1),
        highlight_core=False,
    )

    ax.set_title(
        SPECIES_NAMES[species],
        fontstyle="italic",
        fontweight="normal",
        fontsize=10.5,
        pad=5,
    )

axes[-1].set_xlabel(
    "Position relative to pause site (nt)",
    labelpad=5,
)

fig.subplots_adjust(
    left=0.075,
    right=0.985,
    top=0.91,
    bottom=0.35,
    hspace=0.52,
)

add_colorbar(
    fig,
    mesh,
    rect=[0.33, 0.135, 0.39, 0.035],
)

Path(MAIN_OUTPUT).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(
    MAIN_OUTPUT,
    format="pdf",
    bbox_inches="tight",
    pad_inches=0.05,
)

plt.close(fig)

print("\nFIGURE 5B: PASS")
print("Output:", MAIN_OUTPUT)
print("Heatmaps: 2")
print("Matrix size: 4 x 30")
print("Color range: -50 to +50 pp")

# ============================================================
# 7. Supplementary figure: complete 101 bp
# ============================================================

fig = plt.figure(
    figsize=(7.1, 4.9),
)

gs = fig.add_gridspec(
    5,
    1,
    height_ratios=[
        1, 1, 0.48, 1, 1,
    ],
    left=0.23,
    right=0.985,
    top=0.90,
    bottom=0.24,
    hspace=0.40,
)

panel_settings = [
    (0, "ecoli", "pause", False),
    (1, "bsub", "pause", True),
    (3, "ecoli", "background", False),
    (4, "bsub", "background", True),
]

sup_axes = []

for row, species, sample_type, show_ticks in panel_settings:

    ax = fig.add_subplot(gs[row, 0])

    mesh = draw_heatmap(
        ax=ax,
        species=species,
        sample_type=sample_type,
        positions=FULL_POSITIONS,
        show_xticks=show_ticks,
        highlight_core=True,
    )

    ax.text(
        -0.075,
        0.5,
        SPECIES_NAMES[species],
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontstyle="italic",
        fontsize=9,
    )

    sup_axes.append(ax)

sup_axes[0].set_title(
    "Pause sites",
    fontweight="bold",
    fontsize=10.5,
    pad=6,
)

sup_axes[2].set_title(
    "Matched non-pause sites",
    fontweight="bold",
    fontsize=10.5,
    pad=6,
)

sup_axes[-1].set_xlabel(
    "Position relative to pause site (nt)",
    labelpad=5,
)

add_colorbar(
    fig,
    mesh,
    rect=[0.42, 0.105, 0.38, 0.025],
)

Path(SUP_OUTPUT).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(
    SUP_OUTPUT,
    format="pdf",
    bbox_inches="tight",
    pad_inches=0.05,
)

plt.close(fig)

print("\nSUPPLEMENTARY HEATMAP FIGURE: PASS")
print("Output:", SUP_OUTPUT)
print("Heatmaps: 4")
print("Matrix size: 4 x 101")
print("Color range: -50 to +50 pp")
print("Highlighted region: -15 to +15")

print("\nALL FIGURE 5B PLOTTING: PASS")
