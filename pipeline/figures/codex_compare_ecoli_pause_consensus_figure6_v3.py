#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact


BASES = np.array(list("ACGT"))
BASE_INDEX = {base: idx for idx, base in enumerate(BASES)}
COMPLEMENT = {"A": "T", "C": "G", "G": "C", "T": "A"}
CENTER_INDEX = 100
EXPECTED = {-10: "G", -3: "CT", -2: "G", -1: "CT", 1: "G"}
COLORS = {
    "A": "#222222",
    "C": "#3B63B8",
    "G": "#D73027",
    "T": "#2A9D3F",
}


def bh_adjust(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def summit_rel_to_rnap(rel):
    return rel - 1 if rel <= 0 else rel


def rnap_to_summit_rel(position):
    return position + 1 if position <= -1 else position


def complete_pairs(frame):
    stats = frame.groupby("matched_positive_id")["y_binary"].agg(
        n="size", label_sum="sum", label_nunique="nunique"
    )
    valid = stats.index[
        (stats["n"] == 2)
        & (stats["label_sum"] == 1)
        & (stats["label_nunique"] == 2)
    ]
    return frame[frame["matched_positive_id"].isin(valid)].copy()


def validate_frame(frame, name):
    required = {
        "sequence",
        "y_binary",
        "strand",
        "window_id",
        "matched_positive_id",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{name}: missing columns {sorted(missing)}")
    lengths = frame["sequence"].str.len()
    if not (lengths == 201).all():
        raise ValueError(f"{name}: non-201 bp sequences found")
    invalid = ~frame["sequence"].str.fullmatch("[ACGT]+")
    if invalid.any():
        raise ValueError(f"{name}: non-ACGT sequences found")
    if set(frame["y_binary"].astype(int).unique()) != {0, 1}:
        raise ValueError(f"{name}: labels are not binary")


def sequence_counts(frame, representation):
    pos_sequences = frame.loc[frame["y_binary"] == 1, "sequence"].to_numpy()
    neg_sequences = frame.loc[frame["y_binary"] == 0, "sequence"].to_numpy()
    n_pos = len(pos_sequences)
    n_neg = len(neg_sequences)
    pos_matrix = np.frombuffer(
        "".join(pos_sequences).encode("ascii"), dtype="S1"
    ).reshape(n_pos, 201)
    neg_matrix = np.frombuffer(
        "".join(neg_sequences).encode("ascii"), dtype="S1"
    ).reshape(n_neg, 201)
    pos_counts = np.zeros((201, 4), dtype=np.int64)
    neg_counts = np.zeros((201, 4), dtype=np.int64)

    for base_idx, base in enumerate(BASES):
        query_base = (
            base if representation == "nontemplate" else COMPLEMENT[base]
        ).encode("ascii")
        pos_counts[:, base_idx] = (pos_matrix == query_base).sum(axis=0)
        neg_counts[:, base_idx] = (neg_matrix == query_base).sum(axis=0)
    return pos_counts, neg_counts, n_pos, n_neg


def analyze_representation(frame, dataset_name, representation):
    pos_counts, neg_counts, n_pos, n_neg = sequence_counts(
        frame, representation
    )
    pos_freq = pos_counts / n_pos
    neg_freq = neg_counts / n_neg
    delta = pos_freq - neg_freq
    log2_enrichment = np.log2(
        ((pos_counts + 0.5) / (n_pos + 2.0))
        / ((neg_counts + 0.5) / (n_neg + 2.0))
    )

    rows = []
    pvalues = []
    for index in range(201):
        rel = index - CENTER_INDEX
        rnap_position = summit_rel_to_rnap(rel)
        for base_idx, base in enumerate(BASES):
            pos_count = int(pos_counts[index, base_idx])
            neg_count = int(neg_counts[index, base_idx])
            _, pvalue = fisher_exact(
                [
                    [pos_count, n_pos - pos_count],
                    [neg_count, n_neg - neg_count],
                ],
                alternative="two-sided",
            )
            rows.append(
                {
                    "dataset": dataset_name,
                    "representation": representation,
                    "sequence_index_0based": index,
                    "summit_relative_position": rel,
                    "paper_rnap_position": rnap_position,
                    "base": base,
                    "positive_count": pos_count,
                    "negative_count": neg_count,
                    "positive_frequency": pos_freq[index, base_idx],
                    "negative_frequency": neg_freq[index, base_idx],
                    "frequency_difference": delta[index, base_idx],
                    "log2_enrichment_jeffreys": log2_enrichment[
                        index, base_idx
                    ],
                    "fisher_p": pvalue,
                }
            )
            pvalues.append(pvalue)
    table = pd.DataFrame(rows)
    table["fisher_bh_q"] = bh_adjust(pvalues)

    canonical_rows = []
    canonical_pvalues = []
    for rnap_position, expected_bases in EXPECTED.items():
        rel = rnap_to_summit_rel(rnap_position)
        index = CENTER_INDEX + rel
        base_indices = [BASE_INDEX[base] for base in expected_bases]
        pos_count = int(pos_counts[index, base_indices].sum())
        neg_count = int(neg_counts[index, base_indices].sum())
        pos_frequency = pos_count / n_pos
        neg_frequency = neg_count / n_neg
        _, pvalue = fisher_exact(
            [
                [pos_count, n_pos - pos_count],
                [neg_count, n_neg - neg_count],
            ],
            alternative="two-sided",
        )
        canonical_rows.append(
            {
                "dataset": dataset_name,
                "representation": representation,
                "paper_rnap_position": rnap_position,
                "summit_relative_position": rel,
                "expected_base_group": (
                    "Y(C/T)" if expected_bases == "CT" else expected_bases
                ),
                "positive_count": pos_count,
                "negative_count": neg_count,
                "positive_frequency": pos_frequency,
                "negative_frequency": neg_frequency,
                "frequency_difference": pos_frequency - neg_frequency,
                "log2_enrichment_jeffreys": np.log2(
                    ((pos_count + 0.5) / (n_pos + 1.0))
                    / ((neg_count + 0.5) / (n_neg + 1.0))
                ),
                "fisher_p": pvalue,
                "direction_supported": pos_frequency > neg_frequency,
            }
        )
        canonical_pvalues.append(pvalue)
    canonical = pd.DataFrame(canonical_rows)
    canonical["fisher_bh_q_within_signature"] = bh_adjust(
        canonical_pvalues
    )
    canonical["significant_direction_supported"] = (
        canonical["direction_supported"]
        & (canonical["fisher_bh_q_within_signature"] <= 0.05)
    )
    return table, canonical, pos_freq, neg_freq


def add_logo_letter(ax, letter, x, y_bottom, height):
    if height <= 0:
        return
    font = FontProperties(family="DejaVu Sans", weight="bold")
    glyph = TextPath((0, 0), letter, size=1, prop=font)
    bbox = glyph.get_extents()
    scale_x = 0.78 / bbox.width
    scale_y = height / bbox.height
    transform = (
        Affine2D()
        .scale(scale_x, scale_y)
        .translate(
            x - 0.39 - bbox.x0 * scale_x,
            y_bottom - bbox.y0 * scale_y,
        )
    )
    patch = PathPatch(
        MplPath(transform.transform(glyph.vertices), glyph.codes),
        facecolor=COLORS[letter],
        edgecolor="none",
    )
    ax.add_patch(patch)


def plot_logo(ax, positions, score_matrix):
    for x, scores in enumerate(score_matrix):
        positives = sorted(
            [(BASES[idx], value) for idx, value in enumerate(scores) if value > 0],
            key=lambda item: item[1],
        )
        negatives = sorted(
            [
                (BASES[idx], abs(value))
                for idx, value in enumerate(scores)
                if value < 0
            ],
            key=lambda item: item[1],
        )
        top = 0.0
        for letter, height in positives:
            add_logo_letter(ax, letter, x, top, height)
            top += height
        bottom = 0.0
        for letter, height in negatives:
            bottom -= height
            add_logo_letter(ax, letter, x, bottom, height)
    ax.axhline(0, color="#4A4A4A", linewidth=0.7)
    gap_index = positions.index(1) - 0.5
    ax.axvline(gap_index, color="#777777", linestyle="--", linewidth=0.8)
    ax.set_xlim(-0.6, len(positions) - 0.4)
    ax.set_xticks(range(len(positions)))
    ax.set_xticklabels([str(position) for position in positions])
    ax.set_ylabel("Frequency difference\n(pause - non-pause)")


def make_figure(
    position_tables,
    canonical_table,
    out_root,
    primary_dataset,
):
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
        }
    )
    positions = list(range(-15, 0)) + list(range(1, 6))
    subset = position_tables[
        (position_tables["dataset"] == primary_dataset)
        & (position_tables["representation"] == "nontemplate")
        & (position_tables["paper_rnap_position"].isin(positions))
    ]
    pivot = subset.pivot(
        index="paper_rnap_position",
        columns="base",
        values="frequency_difference",
    ).reindex(positions)[list(BASES)]
    scores = pivot.to_numpy()

    fig = plt.figure(figsize=(7.6, 5.2))
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.35, 1],
        width_ratios=[1.55, 1],
        hspace=0.48,
        wspace=0.52,
    )
    ax_logo = fig.add_subplot(grid[0, :])
    plot_logo(ax_logo, positions, scores)
    ax_logo.set_title(
        "Non-template-strand enrichment around shared pause summit",
        loc="left",
        fontweight="bold",
    )

    ax_heat = fig.add_subplot(grid[1, 0])
    max_abs = max(abs(scores.min()), abs(scores.max()))
    image = ax_heat.imshow(
        scores.T,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-max_abs,
        vmax=max_abs,
        interpolation="nearest",
    )
    ax_heat.set_yticks(range(4))
    ax_heat.set_yticklabels(BASES)
    ax_heat.set_xticks(range(len(positions)))
    ax_heat.set_xticklabels(positions, rotation=90)
    ax_heat.set_xlabel("RNAP position")
    ax_heat.set_ylabel("Non-template base")
    ax_heat.set_title(
        "Position-resolved frequency difference",
        loc="left",
        fontweight="bold",
    )
    colorbar = fig.colorbar(image, ax=ax_heat, fraction=0.035, pad=0.03)
    colorbar.set_label("Pause - non-pause")

    ax_canonical = fig.add_subplot(grid[1, 1])
    plot_data = canonical_table[
        canonical_table["representation"] == "nontemplate"
    ].copy()
    dataset_order = [
        name
        for name in ["all_matched_pairs", "strict500_complete_pairs"]
        if name in set(plot_data["dataset"])
    ]
    marker_map = {"all_matched_pairs": "o", "strict500_complete_pairs": "s"}
    color_map = {
        "all_matched_pairs": "#087F73",
        "strict500_complete_pairs": "#6C757D",
    }
    canonical_positions = list(EXPECTED)
    for dataset_name in dataset_order:
        current = (
            plot_data[plot_data["dataset"] == dataset_name]
            .set_index("paper_rnap_position")
            .reindex(canonical_positions)
        )
        ax_canonical.plot(
            range(len(canonical_positions)),
            current["frequency_difference"] * 100,
            marker=marker_map[dataset_name],
            color=color_map[dataset_name],
            linewidth=1.2,
            markersize=4.5,
            label=dataset_name.replace("_", " "),
        )
    ax_canonical.axhline(0, color="#777777", linewidth=0.7)
    ax_canonical.set_xticks(range(len(canonical_positions)))
    ax_canonical.set_xticklabels(
        [
            f"{position}\n{('Y' if bases == 'CT' else bases)}"
            for position, bases in EXPECTED.items()
        ]
    )
    ax_canonical.set_ylabel("")
    ax_canonical.set_title(
        "Published consensus enrichment\n(percentage points)",
        loc="left",
        fontweight="bold",
    )
    ax_canonical.legend(frameon=False, fontsize=7)

    fig.suptitle(
        "E. coli pause-site consensus check",
        x=0.08,
        y=0.995,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )
    fig.text(
        0.08,
        0.01,
        (
            "201 bp windows are oriented 5-prime to 3-prime along "
            "transcription and shown as the non-template/coding strand. "
            "Dashed line marks the -1/+1 active-site boundary."
        ),
        fontsize=7,
        color="#555555",
    )
    for suffix, kwargs in [
        ("png", {"dpi": 400}),
        ("pdf", {}),
        ("svg", {}),
    ]:
        fig.savefig(
            out_root / f"ecoli_pause_consensus_figure6_check.{suffix}",
            bbox_inches="tight",
            **kwargs,
        )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-tsv", type=Path, required=True)
    parser.add_argument("--strict-tsv", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()

    for path in [args.full_tsv, args.strict_tsv]:
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.out_root.exists():
        raise FileExistsError(args.out_root)
    args.out_root.mkdir(parents=True, exist_ok=False)

    full = pd.read_csv(args.full_tsv, sep="\t", low_memory=False)
    strict = pd.read_csv(args.strict_tsv, sep="\t", low_memory=False)
    full["y_binary"] = full["y_binary"].astype(int)
    strict["y_binary"] = strict["y_binary"].astype(int)
    validate_frame(full, "full")
    validate_frame(strict, "strict500")

    datasets = {
        "all_matched_pairs": complete_pairs(full),
        "strict500_complete_pairs": complete_pairs(strict),
        "strict500_all_retained": strict.copy(),
    }
    all_position_tables = []
    all_canonical_tables = []
    summaries = {}
    for dataset_name, frame in datasets.items():
        validate_frame(frame, dataset_name)
        summaries[dataset_name] = {
            "n_total": int(len(frame)),
            "n_positive": int((frame["y_binary"] == 1).sum()),
            "n_negative": int((frame["y_binary"] == 0).sum()),
            "n_matched_pair_ids": int(frame["matched_positive_id"].nunique()),
            "plus_strand": int((frame["strand"] == "+").sum()),
            "minus_strand": int((frame["strand"] == "-").sum()),
        }
        for representation in ["nontemplate", "template"]:
            position_table, canonical, _, _ = analyze_representation(
                frame, dataset_name, representation
            )
            all_position_tables.append(position_table)
            all_canonical_tables.append(canonical)

    position_tables = pd.concat(all_position_tables, ignore_index=True)
    canonical_table = pd.concat(all_canonical_tables, ignore_index=True)
    position_tables.to_csv(
        args.out_root / "position_base_enrichment_all.tsv",
        sep="\t",
        index=False,
    )
    canonical_table.to_csv(
        args.out_root / "published_consensus_position_check.tsv",
        sep="\t",
        index=False,
    )

    make_figure(
        position_tables,
        canonical_table,
        args.out_root,
        primary_dataset="all_matched_pairs",
    )

    support_summary = {}
    for (dataset_name, representation), group in canonical_table.groupby(
        ["dataset", "representation"]
    ):
        support_summary[f"{dataset_name}:{representation}"] = {
            "direction_supported_of_5": int(group["direction_supported"].sum()),
            "significant_direction_supported_of_5": int(
                group["significant_direction_supported"].sum()
            ),
            "minimum_signature_q": float(
                group["fisher_bh_q_within_signature"].min()
            ),
        }

    qc = {
        "status": "pass",
        "input_orientation": (
            "Stored sequences are 5-prime to 3-prime along transcription and "
            "represent the non-template/coding strand; minus-strand windows "
            "were reverse-complemented during dataset construction."
        ),
        "template_conversion": (
            "Template representation complements each stored base without "
            "reversing position order."
        ),
        "coordinate_mapping": (
            "summit_relative_0 is the last incorporated nucleotide and maps "
            "to RNAP -1; summit +1 maps to RNAP +1; no RNAP position 0."
        ),
        "published_consensus_tested": (
            "G at -10, Y(C/T) at -3, G at -2, Y(C/T) at -1, G at +1"
        ),
        "figure6_orientation_interpretation": (
            "The published consensus is evaluated on the stored "
            "transcription-oriented non-template/coding strand. The template "
            "complement is retained in source tables as an orientation QC."
        ),
        "frequency_pseudocount": 0.5,
        "statistics": (
            "Two-sided Fisher exact test; BH correction across the five "
            "published consensus positions within each dataset and strand "
            "representation."
        ),
        "datasets": summaries,
        "support_summary": support_summary,
    }
    (args.out_root / "consensus_check_qc.json").write_text(
        json.dumps(qc, indent=2),
        encoding="utf-8",
    )
    (args.out_root / "CONSENSUS_CHECK_COMPLETE").write_text(
        "complete\n",
        encoding="utf-8",
    )
    print(json.dumps(qc, indent=2))


if __name__ == "__main__":
    main()
