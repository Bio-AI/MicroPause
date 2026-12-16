#!/usr/bin/env python3
"""Figure 5C: descriptive conditional cross-species detection rates."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ============================================================
# 1. Paths and plotting parameters
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SRC = (
    ROOT / '03_pattern_analysis'
    / 'figure5c_pattern_summary.tsv'
)

OUT = ROOT / '90_manuscript_figures'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8,
    'axes.labelsize': 8,
    'axes.titlesize': 9,
    'axes.linewidth': 0.8,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'xtick.major.size': 3,
    'ytick.major.size': 3,
    'legend.fontsize': 8,
    'legend.frameon': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'mathtext.fontset': 'dejavusans',
    'savefig.facecolor': 'white',
})

SPECIES = {
    'ecoli': 'E. coli',
    'bsub': 'B. subtilis',
}

COLORS = {
    'ecoli': '#00A087',
    'bsub': '#8491B4',
}

MARKERS = {
    'ecoli': 'o',
    'bsub': 's',
}

FEATURES = [
    (
        'ecoli',
        'G-10_Y-1_G+1',
        r'$\mathrm{G}_{-10}\mathrm{Y}_{-1}\mathrm{G}_{+1}$',
    ),
    ('ecoli', '+1G', '+1G'),
    ('bsub', 'TTNTTT', 'TTNTTT'),
    ('bsub', '+1T', '+1T'),
]

PATTERN = 'GGNNNNNTG'

EXPECTED = {
    'ecoli': (3083, 8936),
    'bsub': (1579, 2156),
}

YLABEL = 'Cross-species detection rate (%)'
XLABEL = 'Number of matched nucleotides'


# ============================================================
# 2. Read existing summary and perform QC
# ============================================================

df = pd.read_csv(
    SRC,
    sep='\t',
    dtype={'category': str},
)

keys = [
    'target_species',
    'analysis',
    'feature',
    'stratum',
    'category',
]

assert len(df) == 28
assert not df.duplicated(keys).any()
assert set(df.target_species) == set(SPECIES)

counts = df[[
    'n_group_I',
    'n_group_II',
    'n_total',
]].to_numpy(dtype=float)

assert np.isfinite(counts).all()
assert (counts >= 0).all()
assert np.equal(counts, np.floor(counts)).all()
assert (df.n_total > 0).all()

assert (
    df.n_group_I + df.n_group_II == df.n_total
).all()

assert np.allclose(
    df.detection_pct,
    100 * df.n_group_I / df.n_total,
    rtol=0,
    atol=1e-6,
)

assert np.allclose(
    df.miss_pct,
    100 * df.n_group_II / df.n_total,
    rtol=0,
    atol=1e-6,
)


def select(sp, analysis, feature, stratum, categories):

    sub = df.loc[
        (df.target_species == sp)
        & (df.analysis == analysis)
        & (df.feature == feature)
        & (df.stratum == stratum)
    ]

    assert len(sub) == len(categories)
    assert set(sub.category) == set(categories)

    return sub.set_index('category').loc[categories]


known = {
    (sp, f): select(
        sp,
        'known_feature',
        f,
        'all',
        ['absent', 'present'],
    )
    for sp, f, _ in FEATURES
}

shared = {
    (sp, st): select(
        sp,
        'shared_pattern',
        PATTERN,
        st,
        list('01234'),
    )
    for sp in SPECIES
    for st in ['all', 'known_motif_absent']
}

for sp in SPECIES:

    a = shared[sp, 'all']
    b = shared[sp, 'known_motif_absent']

    cols = ['n_group_I', 'n_group_II']

    assert tuple(a[cols].sum()) == EXPECTED[sp]

    for (s, f), table in known.items():

        if s == sp:

            assert tuple(
                table[cols].sum()
            ) == EXPECTED[sp]

    canonical = known[
        sp,
        'G-10_Y-1_G+1'
        if sp == 'ecoli'
        else 'TTNTTT'
    ]

    assert tuple(b[cols].sum()) == tuple(
        canonical.loc['absent', cols]
    )

    assert (b[cols] <= a[cols]).all().all()

    assert np.array_equal(
        a.loc['4', cols],
        b.loc['4', cols],
    )

print('FIGURE 5C INPUT AND RATE QC: PASS (28 rows)')

OUT.mkdir(exist_ok=True)


# ============================================================
# 3. Shared plotting functions
# ============================================================

def style(ax):

    ax.spines[['top', 'right']].set_visible(False)

    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 20))

    ax.tick_params(
        direction='out',
        width=0.8,
    )

    ax.grid(False)


def save(fig, name):

    path = OUT / name

    fig.savefig(
        path,
        bbox_inches='tight',
        pad_inches=0.06,
    )

    plt.close(fig)

    print('Output:', path)


# ============================================================
# 4. Figure 5C main figure
# ============================================================

fig, (ax, bx) = plt.subplots(
    1,
    2,
    figsize=(7.1, 3.0),
    gridspec_kw={
        'width_ratios': [1.12, 1],
    },
)

fig.subplots_adjust(
    left=0.085,
    right=0.985,
    top=0.77,
    bottom=0.26,
    wspace=0.30,
)

style(ax)
style(bx)


# ------------------------------------------------------------
# Left panel: known pause features
# ------------------------------------------------------------

x = np.array([0, 1, 2.25, 3.25])
w = 0.38

for j, (category, color) in enumerate([
    ('absent', '#B3B3B3'),
    ('present', '#3C5488'),
]):

    vals = [
        known[sp, f].loc[category, 'detection_pct']
        for sp, f, _ in FEATURES
    ]

    bars = ax.bar(
        x + (j - 0.5) * w,
        vals,
        width=w * 0.9,
        color=color,
        edgecolor='none',
        label=category.capitalize(),
    )

    ax.bar_label(
        bars,
        fmt='%.1f',
        padding=2,
        fontsize=7,
    )

ax.set_xlim(-0.55, 3.8)

ax.set_xticks(
    x,
    [f[2] for f in FEATURES],
)

ax.tick_params(
    axis='x',
    length=0,
    pad=5,
)

ax.set_ylabel(YLABEL)

ax.set_title(
    'Known pause features',
    fontweight='bold',
    y=1.17,
)

for sp, center in [
    ('ecoli', 0.5),
    ('bsub', 2.75),
]:

    ax.text(
        center,
        1.045,
        SPECIES[sp],
        transform=ax.get_xaxis_transform(),
        ha='center',
        va='bottom',
        fontstyle='italic',
    )

ax.legend(
    loc='upper center',
    bbox_to_anchor=(0.5, -0.27),
    ncol=2,
    handlelength=1.2,
    columnspacing=1.5,
)


# ------------------------------------------------------------
# Right panel: candidate shared pattern
# ------------------------------------------------------------

for sp in SPECIES:

    bx.plot(
        range(5),
        shared[sp, 'all'].detection_pct.to_numpy(),
        color=COLORS[sp],
        marker=MARKERS[sp],
        ms=4.5,
        lw=1.6,
        label=SPECIES[sp],
    )

bx.set_xticks(range(5))
bx.set_xlim(-0.25, 4.25)

bx.set_xlabel(XLABEL)

bx.set_title(
    'Candidate shared pattern',
    fontweight='bold',
    y=1.17,
)

bx.text(
    0.5,
    1.045,
    '−9G, −8G, −2T, −1G',
    transform=bx.transAxes,
    ha='center',
    va='bottom',
    fontsize=8,
)

bx.legend(
    loc='upper center',
    bbox_to_anchor=(0.5, -0.27),
    ncol=2,
    prop={
        'style': 'italic',
        'size': 8,
    },
    columnspacing=1.3,
)

save(
    fig,
    'Figure_5C_pause_patterns.pdf',
)

print('FIGURE 5C MAIN: PASS')


# ============================================================
# 5. Supplementary figure
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(6.6, 2.8),
    sharey=True,
)

fig.subplots_adjust(
    left=0.09,
    right=0.985,
    top=0.88,
    bottom=0.29,
    wspace=0.24,
)

for ax, sp in zip(axes, SPECIES):

    style(ax)

    ax.set_title(
        SPECIES[sp],
        fontstyle='italic',
        pad=8,
    )

    ax.plot(
        range(5),
        shared[sp, 'all'].detection_pct.to_numpy(),
        color='#3C5488',
        marker='o',
        ms=5,
        lw=1.8,
        label='All Group I and II sites',
    )

    ax.plot(
        range(5),
        shared[
            sp,
            'known_motif_absent',
        ].detection_pct.to_numpy(),
        color='#E64B35',
        marker='o',
        ms=4.0,
        lw=1.5,
        ls='--',
        markerfacecolor='white',
        markeredgewidth=0.9,
        label='Canonical motif absent',
    )

    ax.set_xlim(-0.25, 4.25)
    ax.set_xticks(range(5))
    ax.tick_params(labelleft=True)

axes[0].set_ylabel(YLABEL)

fig.supxlabel(
    XLABEL,
    x=0.537,
    y=0.16,
    fontsize=8,
)

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc='lower center',
    bbox_to_anchor=(0.537, 0.015),
    ncol=2,
    columnspacing=1.8,
)

save(
    fig,
    'Supplementary_shared_pattern_motif_absent.pdf',
)

print('FIGURE 5C SUPPLEMENT: PASS')
print('ALL FIGURE 5C PLOTTING: PASS')
