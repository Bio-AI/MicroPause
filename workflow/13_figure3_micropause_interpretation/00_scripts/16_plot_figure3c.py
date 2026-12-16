#!/usr/bin/env python
# Required Conda environment: tfmodisco
#SBATCH --job-name=mp_fig3c
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=workflow/13_figure3_micropause_interpretation/90_manuscript_figures/00_logs/16_plot_figure3c_%j.log
#SBATCH --open-mode=truncate

import os
import sys

sys.dont_write_bytecode = True

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import logomaker


# ============================================================
# 1. Configuration
# ============================================================

ROOT = (Path(__file__).resolve().parents[2] / '13_figure3_micropause_interpretation')

ANALYSIS = ROOT / "10_tfmodisco_pause_only_pattern_analysis"

COMPARISON = (
    ROOT / "11_tfmodisco_pause_only_pattern_comparison"
)

OUT = ROOT / "90_manuscript_figures"

BASES = list("ACGT")

COORDINATES = np.r_[-15:0, 1:16]

EXPECTED = {
    "ecoli": 16,
    "bsub": 11
}

SPECIES_NAMES = {
    "ecoli": "E. coli",
    "bsub": "B. subtilis"
}

SPECIES_COLORS = {
    "ecoli": "#E64B35",
    "bsub": "#00A087"
}

BASE_COLORS = {
    "A": "#009E73",
    "C": "#0072B2",
    "G": "#C69320",
    "T": "#D55E00"
}

MAIN_PATTERNS = [
    ("ecoli", "pattern_1", 1015, "known"),
    ("bsub", "pattern_1", 184, "known"),
    ("ecoli", "pattern_10", 57, "shared"),
    ("bsub", "pattern_0", 289, "shared")
]

MAIN_KEYS = {
    (species, pattern)
    for species, pattern, _, _ in MAIN_PATTERNS
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "savefig.facecolor": "white",
    "figure.facecolor": "white"
})


# ============================================================
# 2. Load and validate all 27 patterns
# ============================================================

summary = pd.read_csv(
    ANALYSIS / "all_pause_only_pattern_characterization.tsv",
    sep="\t"
)

matrix = pd.read_csv(
    COMPARISON / "pause_anchored_CWM_PPM.tsv.gz",
    sep="\t"
)

similarity = pd.read_csv(
    COMPARISON / "cross_species_full_core_similarity.tsv",
    sep="\t"
)

assert len(summary) == 27

assert summary["n_seqlets"].sum() == 5458

assert summary["analysis"].eq("pause_only").all()

assert matrix["analysis"].eq("pause_only").all()

assert len(matrix) == 27 * 30 * 4

assert not summary.duplicated(
    ["species", "pattern"]
).any()

assert not matrix.duplicated([
    "species",
    "pattern",
    "pause_coordinate",
    "nucleotide"
]).any()

assert np.isfinite(matrix["anchored_CWM"]).all()

assert matrix["coverage_pct"].ge(90).all()

assert set(matrix["pause_coordinate"]) == set(COORDINATES)

assert set(matrix["nucleotide"]) == set(BASES)

patterns = {}

for species, n_expected in EXPECTED.items():

    sub = summary.loc[
        summary["species"].eq(species)
    ]

    assert len(sub) == n_expected

    # Check that all original 50-bp matrices
    # are still available.

    full = pd.read_csv(
        ANALYSIS
        / species
        / "pause_only_full_pattern_matrices.tsv.gz",
        sep="\t"
    )

    assert len(full) == n_expected * 50 * 4

    assert set(full["pattern"]) == set(sub["pattern"])

    assert set(full["pattern_position"]) == set(range(1, 51))

    assert not full.duplicated([
        "pattern",
        "pattern_position",
        "nucleotide"
    ]).any()

    assert np.isfinite(
        full[["CWM", "PPM", "HCWM"]].to_numpy()
    ).all()

    for row in sub.itertuples(index=False):

        selected = matrix.loc[
            matrix["species"].eq(species)
            & matrix["pattern"].eq(row.pattern)
        ]

        assert len(selected) == 30 * 4

        assert selected["n_seqlets"].eq(
            row.n_seqlets
        ).all()

        cwm = selected.pivot(
            index="pause_coordinate",
            columns="nucleotide",
            values="anchored_CWM"
        ).reindex(
            index=COORDINATES,
            columns=BASES
        )

        assert cwm.shape == (30, 4)

        assert np.isfinite(cwm.to_numpy()).all()

        # Consecutive plotting indices.
        # Actual biological coordinates contain no zero.

        cwm.index = np.arange(30)

        patterns[(species, row.pattern)] = {
            "cwm": cwm,
            "n_seqlets": int(row.n_seqlets)
        }

assert len(patterns) == 27

assert set(MAIN_KEYS).issubset(patterns)

for species, name, n_expected, category in MAIN_PATTERNS:

    assert patterns[(species, name)]["n_seqlets"] == n_expected

print("All 27 Pause-only patterns: PASS")

print("Complete 50-bp source matrices: PASS")

print("Pause-coordinate coverage: PASS")

print("Four representative pattern identities: PASS")


# ============================================================
# 3. Verify the shared pattern similarity
# ============================================================

shared = similarity.loc[
    similarity["ecoli_pattern"].eq("pattern_10")
    & similarity["bsub_pattern"].eq("pattern_0")
]

assert len(shared) == 1

shared = shared.iloc[0]

assert str(shared["mutual_best"]).lower() == "true"

assert str(shared["coverage_qc"]).lower() == "true"

a = patterns[
    ("ecoli", "pattern_10")
]["cwm"].to_numpy().ravel()

b = patterns[
    ("bsub", "pattern_0")
]["cwm"].to_numpy().ravel()

cosine = float(
    np.dot(a, b)
    / (np.linalg.norm(a) * np.linalg.norm(b))
)

assert np.isclose(
    cosine,
    float(shared["cwm_cosine"]),
    atol=1e-8,
    rtol=0
)

assert abs(cosine - 0.7829) < 0.0001

print("Shared CWM cosine:", cosine)

print("Shared pattern similarity replay: PASS")


# ============================================================
# 4. Plotting helpers
# ============================================================

from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

HIGHLIGHTS = {
    ("ecoli", "pattern_1"): [
        (-10, -10),
        (-1, 1)
    ],
    ("bsub", "pattern_1"): [
        (-11, -6)
    ],
    ("ecoli", "pattern_10"): [
        (-11, -6),
        (-2, 1)
    ],
    ("bsub", "pattern_0"): [
        (-11, -6),
        (-2, 1)
    ]
}

COORD_TO_INDEX = {
    int(c): i
    for i, c in enumerate(COORDINATES)
}


def get_ylim(keys):

    ymax = max(
        np.maximum(
            patterns[k]["cwm"].to_numpy(), 0
        ).sum(axis=1).max()
        for k in keys
    )

    ymin = min(
        np.minimum(
            patterns[k]["cwm"].to_numpy(), 0
        ).sum(axis=1).min()
        for k in keys
    )

    span = ymax - ymin

    assert span > 0

    return (
        ymin - 0.09 * span,
        ymax + 0.12 * span
    )


def add_highlight(ax, left_coord, right_coord):

    left = COORD_TO_INDEX[left_coord]
    right = COORD_TO_INDEX[right_coord]

    assert right >= left

    # Use transparent dashed boxes.
    # No letter or contribution value is altered.

    rect = Rectangle(
        (left - 0.48, 0.035),
        right - left + 0.96,
        0.93,
        transform=ax.get_xaxis_transform(),
        facecolor="none",
        edgecolor="#777777",
        linewidth=0.65,
        linestyle=(0, (4, 3)),
        zorder=5
    )

    ax.add_patch(rect)


def draw_logo(
    ax,
    key,
    ylim,
    highlight=False,
    show_yticklabels=True
):

    species, name = key

    item = patterns[key]

    cwm = item["cwm"]

    assert cwm.shape == (30, 4)

    assert np.isfinite(cwm.to_numpy()).all()

    # Plot ALL observed nucleotide contributions,
    # including weak and negative values.

    logomaker.Logo(
        cwm,
        ax=ax,
        color_scheme=BASE_COLORS,
        font_name="DejaVu Sans",
        flip_below=True
    )

    ax.set_xlim(-0.65, 29.65)

    ax.set_ylim(*ylim)

    ax.axhline(
        0,
        color="black",
        linewidth=0.5,
        zorder=1
    )

    # Pause boundary between -1 and +1.
    # Use a dotted line to distinguish it
    # from the dashed feature boxes.

    ax.axvline(
        14.5,
        color="#999999",
        linestyle=(0, (1, 2)),
        linewidth=0.65,
        zorder=0
    )

    if highlight:

        for left, right in HIGHLIGHTS.get(key, []):

            add_highlight(ax, left, right)

    tick_coords = [
        -15, -10, -5, 1, 5, 10, 15
    ]

    ax.set_xticks([
        COORD_TO_INDEX[c]
        for c in tick_coords
    ])

    ax.set_xticklabels([
        f"+{c}" if c > 0 else str(c)
        for c in tick_coords
    ])

    ax.yaxis.set_major_locator(
        MaxNLocator(nbins=4)
    )

    ax.tick_params(
        axis="both",
        labelsize=7,
        length=2.5,
        width=0.6
    )

    if not show_yticklabels:

        ax.tick_params(
            axis="y",
            labelleft=False
        )

    pattern_id = name.replace("pattern_", "P")

    ax.set_title(
        f'{pattern_id} (n = {item["n_seqlets"]:,})',
        fontsize=8,
        loc="left",
        pad=4
    )


def check_pdf(path):

    assert path.is_file()

    assert path.stat().st_size > 1000

    with path.open("rb") as f:

        assert f.read(5) == b"%PDF-"

    print(
        f"PDF PASS: {path.name} "
        f"({path.stat().st_size:,} bytes)"
    )


# ============================================================
# 5. Main Figure 3C
# ============================================================

main_ylim = get_ylim(MAIN_KEYS)

fig, axes = plt.subplots(
    2,
    2,
    figsize=(170 / 25.4, 92 / 25.4)
)

fig.subplots_adjust(
    left=0.115,
    right=0.985,
    bottom=0.155,
    top=0.82,
    wspace=0.19,
    hspace=0.76
)

for i, (species, name, _, _) in enumerate(MAIN_PATTERNS):

    r, c = divmod(i, 2)

    draw_logo(
        axes[r, c],
        (species, name),
        main_ylim,
        highlight=True,
        show_yticklabels=(c == 0)
    )

# Species headings.

for c, species in enumerate(["ecoli", "bsub"]):

    position = axes[0, c].get_position()

    center = (position.x0 + position.x1) / 2

    fig.text(
        center,
        0.965,
        SPECIES_NAMES[species],
        ha="center",
        va="center",
        fontsize=10,
        fontstyle="italic",
        color=SPECIES_COLORS[species]
    )

# Short row headings.

fig.text(
    0.55,
    0.91,
    "Known motifs",
    ha="center",
    va="center",
    fontsize=8.5
)

gap_center = (
    axes[0, 0].get_position().y0
    + axes[1, 0].get_position().y1
) / 2

fig.text(
    0.55,
    gap_center,
    "Shared features",
    ha="center",
    va="center",
    fontsize=8.5
)

# Shared axis labels.

fig.text(
    0.025,
    0.49,
    "Contribution (logit)",
    rotation=90,
    ha="center",
    va="center",
    fontsize=8
)

fig.text(
    0.55,
    0.075,
    "Position relative to pause site (nt)",
    ha="center",
    fontsize=8
)

fig.text(
    0.55,
    0.027,
    f"CWM cosine = {cosine:.3f}",
    ha="center",
    fontsize=8
)

main_pdf = OUT / "Figure_3C.pdf"

temp = OUT / ".Figure_3C.tmp.pdf"

fig.savefig(
    temp,
    format="pdf"
)

plt.close(fig)

check_pdf(temp)

temp.replace(main_pdf)


# ============================================================
# 6. Complete supplementary pattern atlases
# ============================================================

def supplementary_atlas(species):

    # Include ALL patterns, including the two
    # representatives already shown in Figure 3C.

    keys = sorted(
        [
            key for key in patterns
            if key[0] == species
        ],
        key=lambda k: int(k[1].split("_")[-1])
    )

    assert len(keys) == EXPECTED[species]

    ylim = get_ylim(keys)

    path = OUT / (
        f"Supplementary_Figure_3C_"
        f"{species}_all_patterns.pdf"
    )

    temp = path.with_name(
        "." + path.stem + ".tmp.pdf"
    )

    pages = 0

    with PdfPages(temp) as pdf:

        # Fixed page dimensions.
        # Always use 3 rows x 2 columns.

        for start in range(0, len(keys), 6):

            subset = keys[start:start + 6]

            fig, axes = plt.subplots(
                3,
                2,
                figsize=(170 / 25.4, 145 / 25.4),
                squeeze=False
            )

            fig.subplots_adjust(
                left=0.115,
                right=0.985,
                bottom=0.105,
                top=0.88,
                wspace=0.19,
                hspace=0.60
            )

            for i, ax in enumerate(axes.flat):

                if i >= len(subset):

                    ax.set_visible(False)

                    continue

                r, c = divmod(i, 2)

                draw_logo(
                    ax,
                    subset[i],
                    ylim,
                    highlight=False,
                    show_yticklabels=(c == 0)
                )

            fig.text(
                0.55,
                0.96,
                SPECIES_NAMES[species],
                color=SPECIES_COLORS[species],
                fontstyle="italic",
                ha="center",
                va="center",
                fontsize=10
            )

            fig.text(
                0.025,
                0.49,
                "Contribution (logit)",
                rotation=90,
                ha="center",
                va="center",
                fontsize=8
            )

            fig.text(
                0.55,
                0.035,
                "Position relative to pause site (nt)",
                ha="center",
                fontsize=8
            )

            pdf.savefig(fig)

            plt.close(fig)

            pages += 1

    check_pdf(temp)

    temp.replace(path)

    print(
        species,
        "complete supplementary patterns:", len(keys),
        "PDF pages:", pages
    )

    return set(keys)


eco_all = supplementary_atlas("ecoli")

bsu_all = supplementary_atlas("bsub")


# ============================================================
# 7. Report shared nucleotide contributions
# ============================================================

eco_cwm = patterns[
    ("ecoli", "pattern_10")
]["cwm"].to_numpy()

bsu_cwm = patterns[
    ("bsub", "pattern_0")
]["cwm"].to_numpy()

eco_positive = np.maximum(eco_cwm, 0)

bsu_positive = np.maximum(bsu_cwm, 0)

eco_norm = np.linalg.norm(eco_positive)

bsu_norm = np.linalg.norm(bsu_positive)

assert eco_norm > 0 and bsu_norm > 0

shared_rows = []

for j, coord in enumerate(COORDINATES):

    for k, base in enumerate(BASES):

        a = float(eco_cwm[j, k])

        b = float(bsu_cwm[j, k])

        if a > 0 and b > 0:

            score = np.sqrt(
                (a / eco_norm)
                * (b / bsu_norm)
            )

            shared_rows.append({
                "position": int(coord),
                "nucleotide": base,
                "ecoli_CWM": a,
                "bsub_CWM": b,
                "shared_score": float(score)
            })

shared_table = pd.DataFrame(
    shared_rows
).sort_values(
    "shared_score",
    ascending=False
)

print("\n===== SHARED POSITIVE CONTRIBUTIONS =====")

print(
    "Coordinates/bases with positive CWM "
    "in both patterns:",
    len(shared_table)
)

print(
    shared_table.round(6).to_string(index=False)
)

print(
    "\nNote: shared_score is descriptive, "
    "not a statistical significance measure."
)


# ============================================================
# 8. Final completeness audit
# ============================================================

assert len(MAIN_KEYS) == 4

assert len(eco_all) == 16

assert len(bsu_all) == 11

assert not eco_all.intersection(bsu_all)

assert (eco_all | bsu_all) == set(patterns)

# Repetition between main and supplementary figures
# is intentional.

assert MAIN_KEYS.issubset(eco_all | bsu_all)

selection_rows = []

for species, name in sorted(
    patterns,
    key=lambda k: (
        k[0],
        int(k[1].split("_")[-1])
    )
):

    key = (species, name)

    category = "supplementary"

    supplementary_file = (
        f"Supplementary_Figure_3C_"
        f"{species}_all_patterns.pdf"
    )

    in_main = key in MAIN_KEYS

    main_file = ""

    for sp, pattern, _, group in MAIN_PATTERNS:

        if key == (sp, pattern):

            category = group

            main_file = "Figure_3C.pdf"

    selection_rows.append({
        "species": species,
        "pattern": name,
        "n_seqlets": patterns[key]["n_seqlets"],
        "category": category,
        "in_main": in_main,
        "main_figure": main_file,
        "supplementary_figure": supplementary_file
    })

selection = pd.DataFrame(selection_rows)

assert len(selection) == 27

assert selection["in_main"].sum() == 4

assert not selection.duplicated([
    "species", "pattern"
]).any()

selection_path = (
    COMPARISON / "figure3c_pattern_selection.tsv"
)

selection_temp = selection_path.with_name(
    "." + selection_path.name + ".tmp"
)

selection.to_csv(
    selection_temp,
    sep="\t",
    index=False
)

selection_temp.replace(selection_path)

print("\n===== FINAL FIGURE 3C QC =====")

print("Main patterns: 4")

print("Complete supplementary Eco patterns: 16")

print("Complete supplementary Bsu patterns: 11")

print("Unique patterns displayed: 27")

print("Intentional main/supplementary overlap: 4")

print("Missing patterns: 0")

print("Duplicate patterns within each atlas: 0")

print("All 30 positions retained in each logo.")

print("All four nucleotide channels retained.")

print("Weak and negative contributions retained.")

print("Original CWM heights preserved.")

print("Vector PDF output only.")

print("No TF-MoDISco reclustering.")

print("No original analysis matrices modified.")

print("FIGURE 3C PLOTTING PASS")
