#!/usr/bin/env python3
"""Plot transcript-aware pause occurrence effects as schematic + RR/q figure."""

from pathlib import Path
import csv

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


RESULT_DIR = Path(
    "/data/szhao_data/03_Bacterial/results/tu_operon_context_annotation_v1/"
    "primary_gfffill_mask_occurrence_statistics_v1"
)
INPUT = RESULT_DIR / "occurrence_vs_internal_cds.tsv"
OUTPUT = RESULT_DIR / "transcript_aware_pause_regions_rr_q_v3.png"
LEGEND = RESULT_DIR / "transcript_aware_pause_regions_rr_q_v3_legend.txt"

REGIONS = [
    "tss_proximal_0_49",
    "leader_post_tss",
    "first_cds_start_0_49",
    "terminal_cds_stop_0_49",
    "tts_trailer_proximal_0_49",
]
LABELS = {
    "tss_proximal_0_49": "TSS downstream\n(0–49 nt)",
    "leader_post_tss": "5′ leader",
    "first_cds_start_0_49": "First CDS start\n(0–49 nt)",
    "terminal_cds_stop_0_49": "Terminal CDS stop\n(last 50 nt)",
    "tts_trailer_proximal_0_49": "TTS trailer",
}
SPECIES = [("ecoli", "E. coli", "#008B7A"), ("bsubtilis", "B. subtilis", "#E16A5B")]


def q_text(q):
    if q < 0.001:
        return "q < 0.001"
    return f"q = {q:.3f}"


def draw_schematic(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0, 0.98, "A  Transcript-aware region map", fontsize=14, fontweight="bold", va="top")
    ax.text(3, 0.84, "transcription →", fontsize=10.5, color="#44514f", va="center")

    segments = [
        (10, 9, "#74A9CF"),
        (20, 14, "#A6CEE3"),
        (35, 13, "#80B1D3"),
        (49, 25, "#D9D9D9"),
        (75, 13, "#FDBF6F"),
        (89, 8, "#FDD0A2"),
    ]
    for x, w, color in segments:
        patch = FancyBboxPatch(
            (x, 0.48), w, 0.12,
            boxstyle="round,pad=0.01,rounding_size=0.9",
            linewidth=0.9, edgecolor="#4E5A58", facecolor=color,
        )
        ax.add_patch(patch)
    callouts = [
        (14.5, 0.72, "TSS downstream\n(0–49 nt)", "bottom"),
        (27, 0.72, "5′ leader", "bottom"),
        (41.5, 0.72, "First CDS start\n(0–49 nt)", "bottom"),
        (61.5, 0.37, "Internal CDS\n(reference)", "top"),
        (81.5, 0.72, "Terminal CDS stop\n(last 50 nt)", "bottom"),
        (93, 0.37, "TTS trailer", "top"),
    ]
    for x, yy, label, valign in callouts:
        ax.annotate(label, xy=(x, 0.60 if valign == "bottom" else 0.48), xytext=(x, yy),
                    ha="center", va=valign, fontsize=8.8, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color="#64716E", lw=0.8))
    ax.vlines(10, 0.42, 0.66, color="#4E5A58", linestyles="--", linewidth=1.0)
    ax.vlines(97, 0.42, 0.66, color="#4E5A58", linestyles="--", linewidth=1.0)
    ax.text(10, 0.34, "TSS", ha="center", fontsize=9.5, fontweight="bold")
    ax.text(97, 0.23, "TTS", ha="center", fontsize=9.5, fontweight="bold")
    ax.text(
        5, 0.08,
        "Panel B compares each coloured region with internal CDS.\n"
        "Segment widths are schematic, not genomic scale.",
        fontsize=9.3, color="#44514f", va="bottom",
    )


def draw_rr_panel(ax, records, species_label, color, show_y):
    sub = [records[region] for region in REGIONS]
    y = list(range(len(REGIONS)))[::-1]
    sig = [row["bh_q_value_global_10_contrasts"] < 0.05 for row in sub]
    for idx, row in enumerate(sub):
        yy = y[idx]
        rr = row["rate_ratio"]
        lo = row["rr_ci_low"]
        hi = row["rr_ci_high"]
        ax.errorbar(
            rr, yy, xerr=[[rr - lo], [hi - rr]],
            fmt="none", color=color, ecolor=color, elinewidth=1.8, capsize=3.4, zorder=2,
        )
        ax.scatter(
            rr, yy, s=48, facecolor=color if sig[idx] else "white", edgecolor=color,
            linewidth=1.7, zorder=3,
        )
        ax.text(3.89, yy, q_text(row["bh_q_value_global_10_contrasts"]), ha="right", va="center",
                fontsize=9.4, color="#273331")
    ax.axvline(1, color="#52615E", linestyle="--", linewidth=1.1, zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(0.70, 4.10)
    ax.set_xticks([0.75, 1, 1.5, 2, 3, 4])
    ax.set_xticklabels(["0.75", "1", "1.5", "2", "3", "4"])
    ax.set_ylim(-0.65, 4.65)
    ax.set_yticks(y)
    if show_y:
        ax.set_yticklabels([LABELS[r] for r in REGIONS], fontsize=10.3)
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#D8E0DE", linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=9.5)
    ax.set_xlabel("Rate ratio relative to internal CDS", fontsize=10.5, labelpad=7)
    ax.set_title(species_label, color=color, fontsize=14, fontweight="bold", pad=16)
    ax.text(3.89, 4.48, "BH q", ha="right", va="bottom", fontsize=9.5, fontweight="bold")
    ax.text(1, -0.61, "reference", ha="center", va="top", fontsize=8.8, color="#52615E")


def main():
    if OUTPUT.exists() or LEGEND.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT} or {LEGEND}")
    with INPUT.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    for row in rows:
        for key in ("rate_ratio", "rr_ci_low", "rr_ci_high", "bh_q_value_global_10_contrasts"):
            row[key] = float(row[key])
    expected = set(REGIONS)
    if {row["region"] for row in rows} != expected:
        raise ValueError("Unexpected regions in occurrence table")
    if {row["species"] for row in rows} != {"ecoli", "bsubtilis"}:
        raise ValueError("Unexpected species in occurrence table")

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.titleweight": "bold", "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(15.0, 5.1), constrained_layout=False)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.58, 1.0, 1.0],
                          left=0.055, right=0.985, top=0.74, bottom=0.22, wspace=0.26)
    ax_s = fig.add_subplot(gs[0, 0])
    draw_schematic(ax_s)
    fig.text(0.555, 0.87, "B  Region-to-reference effects", fontsize=15,
             fontweight="bold", ha="left")
    for j, (key, species_label, color) in enumerate(SPECIES):
        ax = fig.add_subplot(gs[0, j + 1])
        records = {row["region"]: row for row in rows if row["species"] == key}
        draw_rr_panel(ax, records, species_label, color, show_y=(j == 0))
    fig.suptitle("Pause occurrence across transcript-aware regions",
                 x=0.055, y=0.985, ha="left", fontsize=19, fontweight="bold")
    fig.text(
        0.055, 0.075,
        "Points, rate ratio (RR) of pause occurrence per 1,000 covered positions; bars, 95% CI from 1,000 50-kb block bootstraps.\n"
        "Filled points: BH-adjusted q < 0.05; open points: q ≥ 0.05. q values are adjusted across all 10 region-by-species contrasts.",
        fontsize=10.1, color="#44514f", ha="left",
    )
    fig.savefig(OUTPUT, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    LEGEND.write_text(
        "Transcript-aware region associations with pause occurrence. Panel A defines the mutually exclusive regions; internal CDS is the reference. "
        "Panel B shows the occurrence rate ratio (RR) in each boundary-associated region relative to internal CDS, separately for E. coli and B. subtilis. "
        "Occurrence is defined as a formal pause summit at a covered genomic position, normalized per 1,000 covered positions. "
        "Bars are 95% percentile confidence intervals from 1,000 50-kb genomic-block bootstrap resamples. "
        "q values are two-sided Wald-test P values adjusted using Benjamini-Hochberg over the 10 displayed contrasts. "
        "This figure tests within-species region-vs-internal-CDS associations; it does not test a formal species-by-region interaction.\n",
        encoding="utf-8",
    )
    print(f"WROTE {OUTPUT}")
    print(f"WROTE {LEGEND}")


if __name__ == "__main__":
    main()
