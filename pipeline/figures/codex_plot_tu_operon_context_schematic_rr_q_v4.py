#!/usr/bin/env python3
"""Clean schematic-plus-RR figure for transcript-aware pausing regions."""
from pathlib import Path
import csv

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


RESULT_DIR = Path(
    "/data/szhao_data/03_Bacterial/results/tu_operon_context_annotation_v1/"
    "primary_gfffill_mask_occurrence_statistics_v1"
)
INPUT = RESULT_DIR / "occurrence_vs_internal_cds.tsv"
OUTPUT = RESULT_DIR / "transcript_aware_pause_regions_rr_q_v4.png"
LEGEND = RESULT_DIR / "transcript_aware_pause_regions_rr_q_v4_legend.txt"

REGIONS = [
    "tss_proximal_0_49", "leader_post_tss", "first_cds_start_0_49",
    "terminal_cds_stop_0_49", "tts_trailer_proximal_0_49",
]
ROW_LABELS = [
    "TSS downstream (0–49 nt)", "5′ leader", "First CDS start (0–49 nt)",
    "Terminal CDS stop (last 50 nt)", "TTS trailer",
]
COLORS = {"ecoli": "#008B7A", "bsubtilis": "#DF6A5A"}
SPECIES_LABELS = {"ecoli": "E. coli", "bsubtilis": "B. subtilis"}


def q_label(q):
    return "<0.001" if q < 0.001 else f"{q:.3f}"


def draw_map(ax):
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0, 0.98, "A  Transcript-aware region definitions", va="top",
            fontsize=14, fontweight="bold")
    ax.text(5, 0.78, "Transcription →", fontsize=10.5, color="#4B5B58")

    pieces = [
        (5, 15, "TSS\ndownstream", "#7AAACB"),
        (21, 18, "5′\nleader", "#B6D3E5"),
        (40, 19, "First CDS\nstart", "#7AAACB"),
        (60, 34, "Internal CDS\n(reference)", "#D8D8D8"),
        (95, 17, "Terminal CDS\nstop", "#F4BD67"),
        (113, 7, "TTS\ntrailer", "#F7D0A1"),
    ]
    for x, width, label, face in pieces:
        ax.add_patch(FancyBboxPatch(
            (x, 0.34), width, 0.28, boxstyle="round,pad=0.015,rounding_size=0.7",
            linewidth=0.9, edgecolor="#52605D", facecolor=face,
        ))
        ax.text(x + width / 2, 0.48, label, ha="center", va="center",
                fontsize=9.2, fontweight="bold")
    ax.text(5, 0.26, "TSS", ha="left", fontsize=9.5, fontweight="bold")
    ax.text(120, 0.26, "TTS", ha="right", fontsize=9.5, fontweight="bold")
    ax.text(0, 0.06, "Panel B compares each coloured region with internal CDS (grey). Segment widths are schematic.",
            fontsize=9.8, color="#4B5B58")


def draw_rr(ax, ax_q, records, species):
    rows = [records[region] for region in REGIONS]
    y = list(range(len(REGIONS)))[::-1]
    color = COLORS[species]
    for yi, row in zip(y, rows):
        rr, lo, hi, q = (row[k] for k in ("rate_ratio", "rr_ci_low", "rr_ci_high", "bh_q_value_global_10_contrasts"))
        ax.errorbar(rr, yi, xerr=[[rr - lo], [hi - rr]], fmt="none", color=color,
                    elinewidth=1.8, capsize=3.5, zorder=2)
        ax.scatter(rr, yi, s=55, facecolor=color if q < 0.05 else "white",
                   edgecolor=color, linewidth=1.8, zorder=3)
        ax_q.text(0.98, yi, q_label(q), ha="right", va="center", fontsize=10.2, color="#26322F")
    ax.axvline(1, color="#697673", linestyle="--", linewidth=1.1, zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(0.70, 3.20)
    ax.set_xticks([0.75, 1, 1.5, 2, 3])
    ax.set_xticklabels(["0.75", "1", "1.5", "2", "3"], fontsize=9.5)
    ax.set_ylim(-0.65, 4.65)
    ax.set_yticks(y)
    ax.grid(axis="x", color="#DCE4E2", linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(SPECIES_LABELS[species], color=color, fontsize=13.5, fontweight="bold", pad=12)
    ax.set_xlabel("Rate ratio versus internal CDS", fontsize=10.5, labelpad=8)
    ax.text(1, -0.58, "reference", fontsize=8.5, color="#697673", ha="center", va="top")
    ax_q.set_xlim(0, 1)
    ax_q.set_ylim(-0.65, 4.65)
    ax_q.axis("off")
    ax_q.text(0.98, 4.55, "BH q", ha="right", va="bottom", fontsize=10.2, fontweight="bold")


def main():
    if OUTPUT.exists() or LEGEND.exists():
        raise FileExistsError("Refusing to overwrite an existing v4 output")
    with INPUT.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    numeric = ("rate_ratio", "rr_ci_low", "rr_ci_high", "bh_q_value_global_10_contrasts")
    for row in rows:
        for key in numeric:
            row[key] = float(row[key])

    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "axes.linewidth": 0.8,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(13.2, 7.0))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.72, 1.28],
                             left=0.075, right=0.975, top=0.89, bottom=0.15, hspace=0.22)
    ax_map = fig.add_subplot(outer[0])
    draw_map(ax_map)

    lower = outer[1].subgridspec(1, 5, width_ratios=[1.23, 0.32, 0.12, 1.23, 0.32], wspace=0.05)
    ax_e = fig.add_subplot(lower[0])
    ax_eq = fig.add_subplot(lower[1], sharey=ax_e)
    ax_b = fig.add_subplot(lower[3], sharey=ax_e)
    ax_bq = fig.add_subplot(lower[4], sharey=ax_e)
    fig.text(0.075, 0.615, "B  Pause occurrence relative to internal CDS", fontsize=14, fontweight="bold")

    for species, ax, axq in (("ecoli", ax_e, ax_eq), ("bsubtilis", ax_b, ax_bq)):
        records = {row["region"]: row for row in rows if row["species"] == species}
        if set(records) != set(REGIONS):
            raise ValueError(f"Unexpected occurrence table for {species}")
        draw_rr(ax, axq, records, species)
    ax_e.set_yticklabels(ROW_LABELS, fontsize=10.5)
    ax_b.tick_params(axis="y", labelleft=False)

    fig.suptitle("Pause occurrence across transcript-aware regions", x=0.075, ha="left",
                 y=0.97, fontsize=18, fontweight="bold")
    fig.text(
        0.075, 0.055,
        "RR = pause occurrence rate per 1,000 covered positions in the indicated region / internal CDS. "
        "Bars: 95% CI from 1,000 50-kb block bootstraps.  Filled: BH q < 0.05; open: BH q ≥ 0.05.",
        fontsize=9.7, color="#4B5B58", ha="left",
    )
    fig.savefig(OUTPUT, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    LEGEND.write_text(
        "Transcript-aware region analysis of pause occurrence. The grey internal-CDS segment is the reference. "
        "Each rate ratio compares pause occurrence per 1,000 covered positions in the indicated region with internal CDS within the same species. "
        "Bars are 95% percentile confidence intervals from 1,000 50-kb genomic-block bootstrap resamples. "
        "Filled symbols have BH-adjusted q < 0.05; open symbols have q >= 0.05. q values are adjusted across 10 displayed contrasts. "
        "This is a within-species region-versus-reference analysis, not a formal species-by-region interaction test.\n",
        encoding="utf-8",
    )
    print(f"WROTE {OUTPUT}")
    print(f"WROTE {LEGEND}")


if __name__ == "__main__":
    main()
