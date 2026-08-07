#!/usr/bin/env python3

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUT_DIR = Path(
    "/data/szhao_data/03_Bacterial/results/model_cnn/"
    "seqonly201_strict500_seed42_v1/"
    "tfmodisco_validation_test_comparison_v1"
)
PAIR_TABLE = OUT_DIR / "validation_test_all_pairwise_matches.tsv"
BEST_TABLE = OUT_DIR / "validation_motif_test_confirmation_summary.tsv"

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
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

pair_table = pd.read_csv(PAIR_TABLE, sep="\t")
best_table = pd.read_csv(BEST_TABLE, sep="\t")
validation_labels = sorted(
    pair_table["validation_pattern"].unique(),
    key=lambda name: int(name.rsplit("_", 1)[1]),
)
test_labels = sorted(
    pair_table["test_pattern"].unique(),
    key=lambda name: int(name.rsplit("_", 1)[1]),
)

q_matrix = (
    pair_table.pivot(
        index="validation_pattern",
        columns="test_pattern",
        values="tomtom_bh_q",
    )
    .loc[validation_labels, test_labels]
    .to_numpy()
)
contribution_matrix = (
    pair_table.pivot(
        index="validation_pattern",
        columns="test_pattern",
        values="pause_aligned_contribution_pearson",
    )
    .loc[validation_labels, test_labels]
    .to_numpy()
)
negative_log_q = -np.log10(np.clip(q_matrix, 1e-300, 1.0))
plot_log_q = np.minimum(negative_log_q, 20)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(7.2, 4.45),
    gridspec_kw={"wspace": 0.48},
)

image_q = axes[0].imshow(
    plot_log_q,
    cmap="Blues",
    vmin=0,
    vmax=max(5, float(np.nanmax(plot_log_q))),
    aspect="auto",
)
axes[0].set_title("Sequence match: −log10(BH-q)", fontweight="bold")
axes[0].set_xlabel("Test patterns")
axes[0].set_ylabel("Validation patterns")

image_c = axes[1].imshow(
    contribution_matrix,
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
    aspect="auto",
)
axes[1].set_title("Pause-aligned contribution Pearson r", fontweight="bold")
axes[1].set_xlabel("Test patterns")

axes[0].set_xticks(
    np.arange(len(test_labels)), test_labels, rotation=45, ha="right"
)
axes[0].set_yticks(np.arange(len(validation_labels)), validation_labels)
axes[1].set_xticks(
    np.arange(len(test_labels)), test_labels, rotation=45, ha="right"
)
axes[1].set_yticks(np.arange(len(validation_labels)))
axes[1].set_yticklabels([])
for ax in axes:
    ax.tick_params(length=0)

test_index = {name: index for index, name in enumerate(test_labels)}
validation_index = {
    name: index for index, name in enumerate(validation_labels)
}
for row in best_table.itertuples(index=False):
    marker = "●" if row.reciprocal_best else "×"
    axes[0].text(
        test_index[row.best_test_pattern],
        validation_index[row.validation_pattern],
        marker,
        ha="center",
        va="center",
        color="#D55E5E",
        fontsize=8,
        fontweight="bold",
    )

colorbar_q = fig.colorbar(image_q, ax=axes[0], fraction=0.046, pad=0.035)
colorbar_q.set_label("−log10(BH-q), clipped at 20", labelpad=5)
colorbar_c = fig.colorbar(image_c, ax=axes[1], fraction=0.046, pad=0.035)
colorbar_c.set_label("Pearson r", labelpad=5)

fig.suptitle(
    "Independent Test confirmation of Validation TF-MoDISco motifs",
    x=0.08,
    y=0.995,
    ha="left",
    fontsize=10,
    fontweight="bold",
)
fig.text(
    0.08,
    0.965,
    "● reciprocal best match; × Validation-best only | "
    "Validation n=5,241; Test n=5,190",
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
        OUT_DIR
        / f"validation_test_motif_confirmation_heatmaps_v2.{extension}",
        bbox_inches="tight",
        **kwargs,
    )
plt.close(fig)
print("heatmap_v2_complete")
