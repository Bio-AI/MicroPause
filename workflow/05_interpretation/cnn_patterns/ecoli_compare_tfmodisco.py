#!/usr/bin/env python3

import json
import os
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
from memelite.tomtom import tomtom
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(os.environ.get("PAUSING_PROJECT_ROOT", "/data/szhao_data/03_xijun"))
MODEL_ROOT = PROJECT_ROOT / "05_results/02_models/ecoli/cnn/seed42"
VAL_H5 = (
    MODEL_ROOT
    / "tfmodisco_validation_discovery_v2"
    / "validation_discovery_modisco_results.h5"
)
TEST_H5 = (
    MODEL_ROOT
    / "tfmodisco_test_confirmation_v1"
    / "test_confirmation_modisco_results.h5"
)
OUT_DIR = MODEL_ROOT / "tfmodisco_validation_test_comparison_v1"

BASES = np.array(["A", "C", "G", "T"])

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


def numeric_pattern_sort(name):
    return int(name.rsplit("_", 1)[1])


def load_patterns(path):
    patterns = []
    with h5py.File(path, "r") as handle:
        for name in sorted(
            handle["pos_patterns"].keys(), key=numeric_pattern_sort
        ):
            group = handle["pos_patterns"][name]
            probability = group["sequence"][...].astype(float)
            contribution = group["contrib_scores"][...].astype(float)
            seqlets = group["seqlets"]
            starts = seqlets["start"][...].astype(int)
            ends = seqlets["end"][...].astype(int)
            n_seqlets = int(np.ravel(seqlets["n_seqlets"][...])[0])
            median_start = int(np.rint(np.median(starts)))
            relative_positions = (
                median_start + np.arange(probability.shape[0]) - 100
            )
            midpoint_relative = (starts + ends) / 2.0 - 100.0
            absolute_profile = np.abs(contribution).sum(axis=1)
            informative = np.flatnonzero(
                absolute_profile >= 0.30 * absolute_profile.max()
            )
            core_start = int(relative_positions[informative[0]])
            core_end = int(relative_positions[informative[-1]])
            consensus = "".join(BASES[np.argmax(probability, axis=1)])
            core_consensus = consensus[
                int(informative[0]) : int(informative[-1]) + 1
            ]
            patterns.append(
                {
                    "name": name,
                    "probability": probability,
                    "contribution": contribution,
                    "n_seqlets": n_seqlets,
                    "median_midpoint": float(np.median(midpoint_relative)),
                    "relative_positions": relative_positions,
                    "core_start": core_start,
                    "core_end": core_end,
                    "core_consensus": core_consensus,
                }
            )
    return patterns


def bh_adjust(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def pause_aligned_similarity(val, test):
    start = min(val["core_start"], test["core_start"])
    end = max(val["core_end"], test["core_end"])
    positions = np.arange(start, end + 1)

    def select(pattern, field):
        lookup = {
            int(position): row
            for position, row in zip(
                pattern["relative_positions"], pattern[field]
            )
        }
        return np.vstack([lookup[position] for position in positions])

    val_probability = select(val, "probability")
    test_probability = select(test, "probability")
    val_contribution = select(val, "contribution")
    test_contribution = select(test, "contribution")

    seq_a = (val_probability - 0.25).ravel()
    seq_b = (test_probability - 0.25).ravel()
    seq_denominator = np.linalg.norm(seq_a) * np.linalg.norm(seq_b)
    sequence_cosine = (
        float(np.dot(seq_a, seq_b) / seq_denominator)
        if seq_denominator > 0
        else np.nan
    )

    contrib_a = val_contribution.ravel()
    contrib_b = test_contribution.ravel()
    contribution_pearson = (
        float(np.corrcoef(contrib_a, contrib_b)[0, 1])
        if np.std(contrib_a) > 0 and np.std(contrib_b) > 0
        else np.nan
    )
    return sequence_cosine, contribution_pearson


if OUT_DIR.exists():
    raise SystemExit(f"Output directory already exists: {OUT_DIR}")
OUT_DIR.mkdir(parents=True)

validation_patterns = load_patterns(VAL_H5)
test_patterns = load_patterns(TEST_H5)

validation_pfms = [
    pattern["probability"].T for pattern in validation_patterns
]
test_pfms = [pattern["probability"].T for pattern in test_patterns]

p_values, scores, offsets, overlaps, strands = tomtom(
    validation_pfms,
    test_pfms,
    n_nearest=None,
    reverse_complement=True,
    n_jobs=1,
)
q_values = bh_adjust(p_values.ravel()).reshape(p_values.shape)

best_test_for_validation = np.argmin(p_values, axis=1)
best_validation_for_test = np.argmin(p_values, axis=0)

pair_rows = []
sequence_cosine_matrix = np.zeros_like(p_values, dtype=float)
contribution_pearson_matrix = np.zeros_like(p_values, dtype=float)

for validation_index, validation_pattern in enumerate(validation_patterns):
    for test_index, test_pattern in enumerate(test_patterns):
        sequence_cosine, contribution_pearson = pause_aligned_similarity(
            validation_pattern, test_pattern
        )
        sequence_cosine_matrix[validation_index, test_index] = sequence_cosine
        contribution_pearson_matrix[
            validation_index, test_index
        ] = contribution_pearson
        pair_rows.append(
            {
                "validation_pattern": validation_pattern["name"],
                "test_pattern": test_pattern["name"],
                "tomtom_p": float(p_values[validation_index, test_index]),
                "tomtom_bh_q": float(q_values[validation_index, test_index]),
                "tomtom_score": float(scores[validation_index, test_index]),
                "tomtom_offset": int(offsets[validation_index, test_index]),
                "tomtom_overlap": int(overlaps[validation_index, test_index]),
                "tomtom_strand": (
                    "+"
                    if int(strands[validation_index, test_index]) == 0
                    else "-"
                ),
                "pause_aligned_sequence_cosine": sequence_cosine,
                "pause_aligned_contribution_pearson": contribution_pearson,
                "validation_median_midpoint": validation_pattern[
                    "median_midpoint"
                ],
                "test_median_midpoint": test_pattern["median_midpoint"],
                "absolute_center_difference": abs(
                    validation_pattern["median_midpoint"]
                    - test_pattern["median_midpoint"]
                ),
                "validation_n_seqlets": validation_pattern["n_seqlets"],
                "test_n_seqlets": test_pattern["n_seqlets"],
            }
        )

pair_table = pd.DataFrame(pair_rows)
pair_table.to_csv(
    OUT_DIR / "validation_test_all_pairwise_matches.tsv",
    sep="\t",
    index=False,
)

best_rows = []
for validation_index, validation_pattern in enumerate(validation_patterns):
    test_index = int(best_test_for_validation[validation_index])
    test_pattern = test_patterns[test_index]
    row = pair_table[
        (pair_table["validation_pattern"] == validation_pattern["name"])
        & (pair_table["test_pattern"] == test_pattern["name"])
    ].iloc[0]
    reciprocal_best = bool(
        best_validation_for_test[test_index] == validation_index
    )
    independently_confirmed = bool(
        row["tomtom_bh_q"] <= 0.05
        and row["tomtom_strand"] == "+"
        and row["absolute_center_difference"] <= 5
    )
    best_rows.append(
        {
            "validation_pattern": validation_pattern["name"],
            "validation_core_consensus": validation_pattern[
                "core_consensus"
            ],
            "validation_n_seqlets": validation_pattern["n_seqlets"],
            "best_test_pattern": test_pattern["name"],
            "test_core_consensus": test_pattern["core_consensus"],
            "test_n_seqlets": test_pattern["n_seqlets"],
            "tomtom_p": row["tomtom_p"],
            "tomtom_bh_q": row["tomtom_bh_q"],
            "tomtom_overlap": int(row["tomtom_overlap"]),
            "tomtom_strand": row["tomtom_strand"],
            "pause_aligned_sequence_cosine": row[
                "pause_aligned_sequence_cosine"
            ],
            "pause_aligned_contribution_pearson": row[
                "pause_aligned_contribution_pearson"
            ],
            "validation_median_midpoint": row[
                "validation_median_midpoint"
            ],
            "test_median_midpoint": row["test_median_midpoint"],
            "absolute_center_difference": row[
                "absolute_center_difference"
            ],
            "reciprocal_best": reciprocal_best,
            "independently_confirmed": independently_confirmed,
            "strong_one_to_one_replication": (
                independently_confirmed and reciprocal_best
            ),
        }
    )

best_table = pd.DataFrame(best_rows)
best_table.to_csv(
    OUT_DIR / "validation_motif_test_confirmation_summary.tsv",
    sep="\t",
    index=False,
)

negative_log_q = -np.log10(np.clip(q_values, 1e-300, 1.0))
plot_log_q = np.minimum(negative_log_q, 20)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(7.2, 4.6),
    gridspec_kw={"wspace": 0.34},
)
validation_labels = [pattern["name"] for pattern in validation_patterns]
test_labels = [pattern["name"] for pattern in test_patterns]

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
    contribution_pearson_matrix,
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
    aspect="auto",
)
axes[1].set_title("Pause-aligned contribution Pearson r", fontweight="bold")
axes[1].set_xlabel("Test patterns")

for ax in axes:
    ax.set_xticks(np.arange(len(test_labels)), test_labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(validation_labels)), validation_labels)
    ax.tick_params(length=0)

for validation_index, test_index in enumerate(best_test_for_validation):
    reciprocal = (
        best_validation_for_test[test_index] == validation_index
    )
    marker = "●" if reciprocal else "×"
    axes[0].text(
        test_index,
        validation_index,
        marker,
        ha="center",
        va="center",
        color="#D55E5E",
        fontsize=8,
        fontweight="bold",
    )

colorbar_q = fig.colorbar(image_q, ax=axes[0], fraction=0.046, pad=0.04)
colorbar_q.set_label("−log10(BH-q), clipped at 20")
colorbar_c = fig.colorbar(image_c, ax=axes[1], fraction=0.046, pad=0.04)
colorbar_c.set_label("Pearson r")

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
        OUT_DIR / f"validation_test_motif_confirmation_heatmaps.{extension}",
        bbox_inches="tight",
        **kwargs,
    )
plt.close(fig)

summary = {
    "status": "pass",
    "validation_patterns": len(validation_patterns),
    "test_patterns": len(test_patterns),
    "pairwise_tests": int(p_values.size),
    "multiple_testing": "Benjamini-Hochberg across all Validation-Test pairs",
    "confirmation_rule": (
        "Tomtom-lite BH-q <= 0.05, same transcript orientation, and absolute "
        "difference in median pause-relative midpoint <= 5 bp"
    ),
    "strong_one_to_one_rule": (
        "independently confirmed and reciprocal best match"
    ),
    "independently_confirmed_validation_patterns": int(
        best_table["independently_confirmed"].sum()
    ),
    "strong_one_to_one_validation_patterns": int(
        best_table["strong_one_to_one_replication"].sum()
    ),
    "all_validation_patterns_confirmed": bool(
        best_table["independently_confirmed"].all()
    ),
    "all_inputs_finite": bool(
        np.isfinite(p_values).all()
        and np.isfinite(sequence_cosine_matrix).all()
        and np.isfinite(contribution_pearson_matrix).all()
    ),
    "validation_h5": str(VAL_H5),
    "test_h5": str(TEST_H5),
    "best_match_table": str(
        OUT_DIR / "validation_motif_test_confirmation_summary.tsv"
    ),
}
with open(OUT_DIR / "validation_test_confirmation_qc.json", "w") as handle:
    json.dump(summary, handle, indent=2)

(OUT_DIR / "VALIDATION_TEST_COMPARISON_COMPLETE").write_text("complete\n")
print(json.dumps(summary, indent=2))
