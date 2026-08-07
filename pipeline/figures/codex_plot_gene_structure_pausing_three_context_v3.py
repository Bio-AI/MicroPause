#!/usr/bin/env python3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REMOTE_BASE = Path("/data/szhao_data/03_Bacterial")
if REMOTE_BASE.is_dir():
    INPUT = REMOTE_BASE / "results/gene_structure_pausing_three_context_v2/context_summary.tsv"
    OUTPUT = REMOTE_BASE / "results/gene_structure_pausing_three_context_v2/gene_structure_pausing_three_context_v3.png"
else:
    ROOT = Path(__file__).resolve().parents[1]
    INPUT = ROOT / "work/gene_structure_context_summary_286178.tsv"
    OUTPUT = ROOT / "outputs/gene_structure_pausing_three_context_v3.png"

CONTEXTS = ["gene_body", "antisense_gene_body", "intergenic_unannotated"]
LABELS = ["Sense gene body", "Antisense gene body", "Intergenic"]
SPECIES = ["E. coli", "B. subtilis"]
COLORS = {"E. coli": "#008C76", "B. subtilis": "#E36A5C"}
OFFSETS = {"E. coli": -0.10, "B. subtilis": 0.10}


def main():
    if OUTPUT.exists():
        raise RuntimeError(f"Refusing to overwrite {OUTPUT}")
    data = pd.read_csv(INPUT, sep="\t")
    expected = {(species, context) for species in SPECIES for context in CONTEXTS}
    observed = set(zip(data["species"], data["context"]))
    if observed != expected:
        raise RuntimeError(f"Unexpected species/context rows: {observed ^ expected}")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 10.5,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.5), dpi=160)
    fig.subplots_adjust(left=0.19, right=0.975, bottom=0.18, top=0.72, wspace=0.43)
    y = np.arange(len(CONTEXTS))
    legend_handles = []

    for species in SPECIES:
        sub = data.loc[data["species"] == species].set_index("context").loc[CONTEXTS]
        color = COLORS[species]
        ypos = y + OFFSETS[species]

        rate = sub["pause_rate_per_1000_covered_ge1"].to_numpy(float)
        rate_lo = sub["pause_rate_ci_low"].to_numpy(float)
        rate_hi = sub["pause_rate_ci_high"].to_numpy(float)
        handle = axes[0].errorbar(
            rate,
            ypos,
            xerr=np.vstack([rate - rate_lo, rate_hi - rate]),
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.5,
            capsize=3,
            markersize=6.5,
            label=species,
            zorder=3,
        )
        legend_handles.append(handle)

        strength = sub["median_log2_signal_plus1"].to_numpy(float)
        strength_lo = sub["median_log2_signal_ci_low"].to_numpy(float)
        strength_hi = sub["median_log2_signal_ci_high"].to_numpy(float)
        axes[1].errorbar(
            strength,
            ypos,
            xerr=np.vstack([strength - strength_lo, strength_hi - strength]),
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.5,
            capsize=3,
            markersize=6.5,
            zorder=3,
        )

        for ax, values in [(axes[0], rate), (axes[1], strength)]:
            for xi, yi, value in zip(values, ypos, values):
                ax.annotate(
                    f"{value:.2f}",
                    (xi, yi),
                    xytext=(7, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=8.5,
                    color=color,
                )

    for ax in axes:
        ax.set_yticks(y)
        ax.set_yticklabels(LABELS)
        ax.invert_yaxis()
        ax.grid(axis="x", color="#D8DEDD", linewidth=0.8, alpha=0.85)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=3.5, width=0.9)

    axes[0].set_xlim(0.8, 9.75)
    axes[1].set_xlim(6.28, 7.66)
    axes[0].set_title("A  Pause occurrence", fontweight="bold", pad=9)
    axes[1].set_title("B  Pause strength", fontweight="bold", pad=9)
    axes[0].set_xlabel("Pauses per 1,000 covered positions\n(strand-specific)", labelpad=8)
    axes[1].set_xlabel("Median log2(shared-summit signal + 1)", labelpad=8)

    fig.suptitle(
        "Antisense gene bodies show reduced RNA polymerase pausing",
        x=0.5,
        y=0.965,
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.875,
        "Points show observed values; whiskers are 95% CIs from 1,000 chromosome 50-kb block bootstraps.",
        ha="center",
        va="center",
        fontsize=9.3,
        color="#4D5A57",
    )
    fig.legend(
        legend_handles,
        SPECIES,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.835),
        ncol=2,
        frameon=False,
        fontsize=10.5,
        handlelength=1.8,
        columnspacing=2.2,
    )
    fig.savefig(OUTPUT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
