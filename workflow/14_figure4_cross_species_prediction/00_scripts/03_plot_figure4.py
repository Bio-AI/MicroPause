#!/usr/bin/env python3
"""Publication figures for reciprocal transfer and downsampling."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    roc_curve,
)

# ============================================================
# 1. Paths and global settings
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

FIG2 = ROOT / "12_figure2_micropause_prediction"
FIG4 = ROOT / "14_figure4_cross_species_prediction"

WITHIN_PRED = (
    FIG2 / "04_figure2b_test_evaluation"
    / "figure2b_test_predictions.tsv.gz"
)

CROSS_PRED = (
    FIG4 / "01_test_evaluation"
    / "figure4_cross_species_predictions.tsv.gz"
)

METRICS = (
    FIG4 / "01_test_evaluation"
    / "figure4_test_metrics.tsv"
)

DOWNSAMPLING = (
    FIG4 / "02_downsampling"
    / "downsampling_test_metrics.tsv"
)

OUT = FIG4 / "90_manuscript_figures"

MAIN_PDF = OUT / "Figure_4AB_cross_species_prediction.pdf"
SUPP_PDF = OUT / "Supplementary_downsampling_control.pdf"

SPECIES = ("ecoli", "bsub")
SEEDS = (1, 2, 3)

EXPECTED_TEST = {
    "ecoli": 28588,
    "bsub": 8268,
}

COLORS = {
    "ecoli": "#00A087",
    "bsub": "#8491B4",
}

MODEL_NAMES = {
    "ecoli": "MicroPause-Eco",
    "bsub": "MicroPause-Bsu",
}

SPECIES_LABELS = {
    "ecoli": r"$\it{E.\ coli}$",
    "bsub": r"$\it{B.\ subtilis}$",
}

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
    "legend.fontsize": 8,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

TICKS = np.linspace(0, 1, 6)


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


# ============================================================
# 2. Load existing predictions and metrics
# ============================================================

def load_predictions(path):
    df = pd.read_csv(
        path,
        sep="\t",
        dtype={"pair_id": str},
        low_memory=False,
    )

    # Accommodate existing prediction column naming.
    candidates = [
        "pause_probability",
        "probability",
        "predicted_probability",
        "probability_pause",
        "pred_prob",
        "score",
    ]

    available = [
        c for c in candidates if c in df.columns
    ]

    if "pause_probability" in available:
        col = "pause_probability"
    elif len(available) == 1:
        col = available[0]
    else:
        raise RuntimeError(
            f"Cannot identify probability column in {path}.\n"
            f"Available columns: {df.columns.tolist()}"
        )

    if col != "pause_probability":
        df = df.rename(
            columns={col: "pause_probability"}
        )

    return df


within = load_predictions(WITHIN_PRED)

within = within.loc[
    within["length_bp"].eq(101)
    & within["model"].eq("MicroPause")
].copy()

within["source_species"] = within["species"]
within["target_species"] = within["species"]

cross = load_predictions(CROSS_PRED)

cross = cross.loc[
    cross["length_bp"].eq(101)
].copy()

columns = [
    "source_species",
    "target_species",
    "length_bp",
    "seed",
    "pair_id",
    "label",
    "pause_probability",
]

pred = pd.concat(
    [
        within[columns],
        cross[columns],
    ],
    ignore_index=True,
)

pred["seed"] = pd.to_numeric(
    pred["seed"]
).astype(int)

metrics = pd.read_csv(
    METRICS,
    sep="\t",
)

metrics["seed"] = pd.to_numeric(
    metrics["seed"]
).astype(int)

metrics = metrics.loc[
    metrics["length_bp"].eq(101)
].copy()

keys = [
    "source_species",
    "target_species",
    "seed",
]

expected = {
    (source, target, seed)
    for source in SPECIES
    for target in SPECIES
    for seed in SEEDS
}

assert len(metrics) == 12
assert set(
    metrics[keys].itertuples(
        index=False, name=None
    )
) == expected

assert len(pred) == 221136

assert not pred.duplicated(
    keys + ["pair_id", "label"]
).any()

assert pred["label"].isin([0, 1]).all()

assert np.isfinite(
    pred["pause_probability"]
).all()

assert pred["pause_probability"].between(
    0, 1
).all()

# ============================================================
# 3. Confirm test-set identity and reproduce reported metrics
# ============================================================

for target in SPECIES:

    test_keys = None

    for source in SPECIES:
        for seed in SEEDS:

            sub = pred.loc[
                pred["source_species"].eq(source)
                & pred["target_species"].eq(target)
                & pred["seed"].eq(seed)
            ]

            assert len(sub) == EXPECTED_TEST[target]

            assert (
                sub["label"].sum()
                == EXPECTED_TEST[target] // 2
            )

            observed_keys = set(zip(
                sub["pair_id"],
                sub["label"],
            ))

            if test_keys is None:
                test_keys = observed_keys
            else:
                assert observed_keys == test_keys

            y = sub["label"].to_numpy()
            p = sub["pause_probability"].to_numpy()

            ap = average_precision_score(y, p)
            auc = roc_auc_score(y, p)

            ref = metrics.loc[
                metrics["source_species"].eq(source)
                & metrics["target_species"].eq(target)
                & metrics["seed"].eq(seed)
            ]

            assert len(ref) == 1

            ref = ref.iloc[0]

            if (
                abs(ap - ref["test_AUPRC"]) > 1e-5
                or abs(auc - ref["test_AUROC"]) > 1e-5
            ):
                raise RuntimeError(
                    f"Metric mismatch: {source} -> "
                    f"{target}, seed={seed}"
                )

            print(
                f"METRIC QC PASS: {source} -> "
                f"{target}, seed={seed}, "
                f"AUPRC={ap:.6f}, AUROC={auc:.6f}"
            )


# ============================================================
# 4. Average PR and ROC curves across three seeds
# ============================================================

def mean_curves(source, target):

    pr_curves = []
    roc_curves = []

    for seed in SEEDS:

        sub = pred.loc[
            pred["source_species"].eq(source)
            & pred["target_species"].eq(target)
            & pred["seed"].eq(seed)
        ]

        y = sub["label"].to_numpy()
        p = sub["pause_probability"].to_numpy()

        precision, recall, _ = (
            precision_recall_curve(y, p)
        )

        # Convert recall to ascending order.
        recall = recall[::-1]
        precision = precision[::-1]

        # Preserve stepwise PR representation.
        r_unique, idx = np.unique(
            recall,
            return_index=True,
        )

        pr_curves.append((
            r_unique,
            precision[idx],
        ))

        fpr, tpr, _ = roc_curve(
            y,
            p,
            drop_intermediate=False,
        )

        roc_curves.append((fpr, tpr))

    # PR: common recall grid derived from all three runs.
    recall_grid = np.unique(
        np.concatenate(
            [r for r, _ in pr_curves]
        )
    )

    pr_values = []

    for r, p in pr_curves:

        idx = np.searchsorted(
            r,
            recall_grid,
            side="left",
        )

        idx = np.clip(
            idx, 0, len(p) - 1
        )

        pr_values.append(p[idx])

    mean_precision = np.mean(
        pr_values,
        axis=0,
    )

    # ROC: interpolate to a common FPR grid.
    fpr_grid = np.linspace(
        0, 1, 2001
    )

    mean_tpr = np.mean(
        [
            np.interp(fpr_grid, fpr, tpr)
            for fpr, tpr in roc_curves
        ],
        axis=0,
    )

    # Explicitly retain the ROC origin.
    fpr_grid = np.r_[0.0, fpr_grid]
    mean_tpr = np.r_[0.0, mean_tpr]

    return (
        recall_grid,
        mean_precision,
        fpr_grid,
        mean_tpr,
    )


# ============================================================
# 5. Figure 4A and 4B: PR and ROC curves
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(6.8, 6.5),
)

for i, target in enumerate(SPECIES):

    ax_pr = axes[i, 0]
    ax_roc = axes[i, 1]

    # Random prediction baselines.
    ax_pr.axhline(
        0.5,
        color="#969696",
        linewidth=0.8,
        linestyle=(0, (4, 3)),
        zorder=1,
    )

    ax_roc.plot(
        [0, 1],
        [0, 1],
        color="#969696",
        linewidth=0.8,
        linestyle=(0, (4, 3)),
        zorder=1,
    )

    # Colour consistently identifies the training species.
    for source in SPECIES:

        r, p, fpr, tpr = mean_curves(
            source,
            target,
        )

        m = metrics.loc[
            metrics["source_species"].eq(source)
            & metrics["target_species"].eq(target)
        ]

        assert len(m) == 3

        ap = m["test_AUPRC"].mean()
        auc = m["test_AUROC"].mean()

        ax_pr.step(
            r,
            p,
            where="pre",
            color=COLORS[source],
            linewidth=1.6,
            label=(
                f"{MODEL_NAMES[source]} "
                f"({ap:.4f})"
            ),
            zorder=3,
        )

        ax_roc.plot(
            fpr,
            tpr,
            color=COLORS[source],
            linewidth=1.6,
            label=(
                f"{MODEL_NAMES[source]} "
                f"({auc:.4f})"
            ),
            zorder=3,
        )

    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")

    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")

    ax_pr.legend(
        loc="lower left",
        title="AUPRC",
        title_fontsize=8,
        handlelength=1.8,
        borderaxespad=0.6,
    )

    ax_roc.legend(
        loc="lower right",
        title="AUROC",
        title_fontsize=8,
        handlelength=1.8,
        borderaxespad=0.6,
    )

    for ax in (ax_pr, ax_roc):

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        ax.set_aspect(
            "equal",
            adjustable="box",
        )

        ax.set_xticks(TICKS)
        ax.set_yticks(TICKS)

        ax.xaxis.set_major_formatter(
            FormatStrFormatter("%.1f")
        )

        ax.yaxis.set_major_formatter(
            FormatStrFormatter("%.1f")
        )

        clean_axes(ax)

fig.subplots_adjust(
    left=0.12,
    right=0.98,
    bottom=0.09,
    top=0.91,
    wspace=0.38,
    hspace=0.55,
)

# One shared target-species heading for each row.
for i, target in enumerate(SPECIES):

    left = axes[i, 0].get_position()
    right = axes[i, 1].get_position()

    fig.text(
        (left.x0 + right.x1) / 2,
        max(left.y1, right.y1) + 0.025,
        "Test: " + SPECIES_LABELS[target],
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
    )

Path(MAIN_PDF).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(
    MAIN_PDF,
    format="pdf",
    bbox_inches="tight",
    pad_inches=0.05,
)

plt.close(fig)

print("\nFIGURE 4AB: PASS")
print("Output:", MAIN_PDF)


# ============================================================
# 6. Supplementary downsampling grouped bar plots
# ============================================================

ds = pd.read_csv(
    DOWNSAMPLING,
    sep="\t",
)

ds["seed"] = pd.to_numeric(
    ds["seed"]
).astype(int)

assert len(ds) == 18
assert ds["length_bp"].eq(101).all()

# Only comparisons relevant to the specific question.
#
# Left: effect on Eco within-species prediction.
# Right: effect on reciprocal cross-species asymmetry.

panels = [
    {
        "title": "Within-species",
        "groups": [
            {
                "model": "MicroPause-Eco",
                "target": "ecoli",
                "label": "Eco → Eco",
                "color": COLORS["ecoli"],
                "filled": True,
            },
            {
                "model": "MicroPause-Eco-Downsampled",
                "target": "ecoli",
                "label": "Downsampled Eco → Eco",
                "color": COLORS["ecoli"],
                "filled": False,
            },
        ],
    },
    {
        "title": "Cross-species",
        "groups": [
            {
                "model": "MicroPause-Eco",
                "target": "bsub",
                "label": "Eco → Bsu",
                "color": COLORS["ecoli"],
                "filled": True,
            },
            {
                "model": "MicroPause-Eco-Downsampled",
                "target": "bsub",
                "label": "Downsampled Eco → Bsu",
                "color": COLORS["ecoli"],
                "filled": False,
            },
            {
                "model": "MicroPause-Bsu",
                "target": "ecoli",
                "label": "Bsu → Eco",
                "color": COLORS["bsub"],
                "filled": True,
            },
        ],
    },
]

fig, axes = plt.subplots(
    1, 2,
    figsize=(7.0, 3.8),
    sharey=True,
)

x = np.arange(2)
width = 0.22

for ax, panel in zip(axes, panels):

    handles = []
    groups = panel["groups"]

    for i, group in enumerate(groups):

        sub = ds.loc[
            ds["model"].eq(group["model"])
            & ds["target_species"].eq(group["target"])
        ]

        assert len(sub) == 3
        assert set(sub["seed"]) == {1, 2, 3}

        assert sub["test_rows"].eq(
            EXPECTED_TEST[group["target"]]
        ).all()

        means = sub[
            ["test_AUPRC", "test_AUROC"]
        ].mean().to_numpy()

        sds = sub[
            ["test_AUPRC", "test_AUROC"]
        ].std(ddof=1).to_numpy()

        offset = (
            i - (len(groups) - 1) / 2
        ) * 0.26

        face = (
            group["color"]
            if group["filled"]
            else "white"
        )

        ax.bar(
            x + offset,
            means,
            width=width,
            color=face,
            edgecolor=group["color"],
            linewidth=1.0,
            yerr=sds,
            error_kw={
                "ecolor": "#303030",
                "elinewidth": 0.8,
                "capsize": 2.0,
                "capthick": 0.8,
            },
            zorder=2,
        )

        handles.append(
            Patch(
                facecolor=face,
                edgecolor=group["color"],
                linewidth=1.0,
                label=group["label"],
            )
        )

        print(
            f"{group['label']}: "
            f"AUPRC={means[0]:.6f} ± {sds[0]:.6f}; "
            f"AUROC={means[1]:.6f} ± {sds[1]:.6f}"
        )

    ax.axhline(
        0.5,
        color="#969696",
        linestyle=(0, (4, 3)),
        linewidth=0.8,
        zorder=3,
    )

    ax.set_title(
        panel["title"],
        pad=10,
    )

    ax.set_xticks(
        x,
        ["AUPRC", "AUROC"],
    )

    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 1)

    ax.set_yticks(TICKS)

    ax.yaxis.set_major_formatter(
        FormatStrFormatter("%.1f")
    )

    ax.tick_params(
        axis="x",
        length=0,
        pad=6,
    )

    ax.tick_params(
        axis="y",
        labelleft=True,
    )

    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0, -0.18),
        ncol=1,
        fontsize=8,
        handlelength=1.5,
        handletextpad=0.6,
        labelspacing=0.5,
        borderaxespad=0,
    )

    clean_axes(ax)

axes[0].set_ylabel(
    "Test performance"
)

fig.subplots_adjust(
    left=0.10,
    right=0.98,
    top=0.89,
    bottom=0.31,
    wspace=0.32,
)

Path(SUPP_PDF).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(
    SUPP_PDF,
    format="pdf",
    bbox_inches="tight",
    pad_inches=0.05,
)

plt.close(fig)

print("\nSUPPLEMENTARY DOWNSAMPLING FIGURE: PASS")
print("Output:", SUPP_PDF)

print("\nALL FIGURE 4 PLOTTING: PASS")
