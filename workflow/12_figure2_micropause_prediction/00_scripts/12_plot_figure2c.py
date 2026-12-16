#!/usr/bin/env python3
"""Figure 2C: effect of handcrafted features on MicroPause."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib.font_manager import findfont

ROOT = (Path(__file__).resolve().parents[2] / '12_figure2_micropause_prediction')

RAW_FILE = (
    ROOT / "04_figure2b_test_evaluation"
    / "figure2b_test_metrics.tsv"
)

HC_FILE = (
    ROOT / "06_figure2c_feature_ablation"
    / "figure2c_test_metrics.tsv"
)

OUTPUT = (
    ROOT / "90_manuscript_figures"
    / "Figure_2C_handcrafted_features.pdf"
)

# ============================================================
# 1. Load and match held-out test results
# ============================================================

def load_metrics(path, model):
    df = pd.read_csv(path, sep="\t")

    df = df.loc[
        (df["length_bp"] == 101)
        & (df["model"] == model)
    ].copy()

    df["seed"] = pd.to_numeric(df["seed"]).astype(int)

    expected = {
        (species, seed)
        for species in ("ecoli", "bsub")
        for seed in (1, 2, 3)
    }

    observed = set(zip(df["species"], df["seed"]))

    if len(df) != 6 or observed != expected:
        raise RuntimeError(
            f"Unexpected model records: {model}"
        )

    for species, expected_n in [
        ("ecoli", 28588),
        ("bsub", 8268),
    ]:
        sub = df.loc[df["species"] == species]

        if not (sub["test_rows"] == expected_n).all():
            raise RuntimeError(
                f"Test sample count mismatch: {species}"
            )

    return df[
        ["species", "seed", "test_AUPRC", "test_AUROC"]
    ]


raw = load_metrics(RAW_FILE, "MicroPause")
hc = load_metrics(HC_FILE, "MicroPause+HC")

df = raw.merge(
    hc,
    on=["species", "seed"],
    suffixes=("_raw", "_hc"),
    validate="one_to_one",
)

if len(df) != 6:
    raise RuntimeError("Expected six matched comparisons")

metrics = [
    "test_AUPRC_raw",
    "test_AUPRC_hc",
    "test_AUROC_raw",
    "test_AUROC_hc",
]

values = df[metrics].to_numpy(dtype=float)

if not np.isfinite(values).all():
    raise RuntimeError("Non-finite test metrics")

if not ((values >= 0.89) & (values <= 0.94)).all():
    raise RuntimeError("Data outside planned axis limits")

print("DATA QC: PASS")
print(df.to_string(index=False))

# ============================================================
# 2. Publication-style formatting
# ============================================================

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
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
    "legend.fontsize": 10,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

# NPG species colours
SPECIES_STYLE = {
    "ecoli": {
        "label": "E. coli",
        "color": "#00A087",
        "marker": "o",
    },
    "bsub": {
        "label": "B. subtilis",
        "color": "#8491B4",
        "marker": "s",
    },
}

LIMITS = (0.89, 0.94)
TICKS = np.linspace(0.89, 0.94, 6)

# ============================================================
# 3. Draw identity-line scatter plots
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(6.6, 3.5),
)

for ax, metric in zip(axes, ["AUPRC", "AUROC"]):

    # Identity line: equal model performance
    ax.plot(
        LIMITS,
        LIMITS,
        color="#969696",
        linewidth=0.9,
        linestyle=(0, (4, 3)),
        zorder=1,
    )

    for species, style in SPECIES_STYLE.items():
        sub = df.loc[df["species"] == species]

        ax.scatter(
            sub[f"test_{metric}_raw"],
            sub[f"test_{metric}_hc"],
            s=34,
            marker=style["marker"],
            facecolors="none",
            edgecolors=style["color"],
            linewidths=1.35,
            label=style["label"],
            zorder=3,
        )

    ax.set_xlim(LIMITS)
    ax.set_ylim(LIMITS)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xticks(TICKS)
    ax.set_yticks(TICKS)

    ax.xaxis.set_major_formatter(
        FormatStrFormatter("%.2f")
    )
    ax.yaxis.set_major_formatter(
        FormatStrFormatter("%.2f")
    )

    ax.set_title(metric, pad=9)
    ax.set_xlabel("MicroPause", labelpad=6)

    # Clean journal-style axes
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(False)

axes[0].set_ylabel(
    "MicroPause + HC",
    labelpad=7,
)

# One shared legend with italic species names
handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.52, 0.97),
    ncol=2,
    prop={"style": "italic", "size": 10},
    handletextpad=0.4,
    columnspacing=1.8,
    borderaxespad=0,
)

fig.subplots_adjust(
    left=0.12,
    right=0.98,
    bottom=0.16,
    top=0.79,
    wspace=0.32,
)

# ============================================================
# 4. Save vector PDF only
# ============================================================

Path(OUTPUT.parent).mkdir(parents=True, exist_ok=True)
if not OUTPUT.parent.is_dir():
    raise RuntimeError(
        f"Missing figure directory: {OUTPUT.parent}"
    )

fig.savefig(
    OUTPUT,
    format="pdf",
    bbox_inches="tight",
    pad_inches=0.05,
)

plt.close(fig)

# ============================================================
# 5. Print final descriptive results
# ============================================================

print("\n===== Mean test performance =====")

for species in ("ecoli", "bsub"):
    sub = df.loc[df["species"] == species]

    for metric in ("AUPRC", "AUROC"):
        raw_mean = sub[f"test_{metric}_raw"].mean()
        hc_mean = sub[f"test_{metric}_hc"].mean()

        print(
            f"{species:6s} {metric:5s} "
            f"MicroPause={raw_mean:.6f} "
            f"MicroPause+HC={hc_mean:.6f} "
            f"Delta={hc_mean - raw_mean:+.6f}"
        )

print("\nFont:", findfont("DejaVu Sans"))
print("FIGURE 2C: PASS")
print("Output:", OUTPUT)
