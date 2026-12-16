#!/usr/bin/env python
# Required Conda environment: tfmodisco
#SBATCH --job-name=mp_pattern
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=workflow/13_figure3_micropause_interpretation/08_tfmodisco_pattern_analysis/00_logs/12_summarize_tfmodisco_patterns_%j.log
#SBATCH --open-mode=truncate

import os
import sys

sys.dont_write_bytecode = True

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import h5py

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import logomaker


# ============================================================
# 1. Configuration
# ============================================================

ROOT = (Path(__file__).resolve().parents[2] / '13_figure3_micropause_interpretation')

INPUT = ROOT / "05_tfmodisco_inputs"

MODISCO = ROOT / "07_tfmodisco_results"

OUT = ROOT / "08_tfmodisco_pattern_analysis"

BASES = np.asarray(list("ACGT"))

COORDINATES = np.r_[-51:0, 1:51]

COORD_TO_INDEX = {
    int(c): i for i, c in enumerate(COORDINATES)
}

EXPECTED = {
    "ecoli": {
        "positive": 17,
        "negative": 15,
        "test_sequences": 28588
    },
    "bsub": {
        "positive": 17,
        "negative": 6,
        "test_sequences": 8268
    }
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

CORE_FRACTION = 0.90

# Reference features use the original pause coordinates.
# -1 = RNA 3' end
# +1 = incoming nucleotide
# No coordinate zero.

FEATURES = {
    "ecoli": {
        "G_m10": {-10: "G"},
        "Y_m1": {-1: "CT"},
        "G_p1": {1: "G"},
        "elemental_core": {
            -10: "G",
            -1: "CT",
            1: "G"
        }
    },

    "bsub": {
        "T_m11": {-11: "T"},
        "T_m10": {-10: "T"},
        "T_m8": {-8: "T"},
        "T_m7": {-7: "T"},
        "T_m6": {-6: "T"},

        "TTNTTT": {
            -11: "T",
            -10: "T",
            -8: "T",
            -7: "T",
            -6: "T"
        },

        "T_p1": {1: "T"},

        "TTNTTT_and_T_p1": {
            -11: "T",
            -10: "T",
            -8: "T",
            -7: "T",
            -6: "T",
            1: "T"
        },

        "G_m11": {-11: "G"},
        "G_m10": {-10: "G"},
        "Y_m1": {-1: "CT"},
        "A_p1": {1: "A"},

        "Larson_Bsu_core": {
            -11: "G",
            -10: "G",
            -1: "CT",
            1: "A"
        }
    }
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6
})


# ============================================================
# 2. Helpers
# ============================================================

def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def shortest_core(weights, fraction):

    weights = np.asarray(
        weights, dtype=np.float64
    )

    total = weights.sum()

    assert total > 0

    target = fraction * total

    best = None

    for start in range(len(weights)):

        running = 0.0

        for end in range(
            start + 1, len(weights) + 1
        ):

            running += weights[end - 1]

            if running >= target:

                candidate = (
                    end - start,
                    -running,
                    start,
                    end
                )

                if best is None or candidate < best:

                    best = candidate

                break

    assert best is not None

    _, _, start, end = best

    retained = (
        weights[start:end].sum() / total
    )

    assert retained >= fraction - 1e-12

    return start, end, retained


def consensus(ppm, minimum=0.5):

    result = []

    for row in ppm:

        k = int(np.argmax(row))

        if row[k] >= minimum:

            result.append(BASES[k])

        else:

            result.append("N")

    return "".join(result)


def mode_int(values):

    values = np.asarray(values, dtype=int)

    unique, counts = np.unique(
        values, return_counts=True
    )

    k = int(np.argmax(counts))

    return (
        int(unique[k]),
        float(100 * counts[k] / len(values))
    )


def percentage(mask):

    mask = np.asarray(mask)

    if mask.size == 0:

        return np.nan

    return float(100 * mask.mean())


def match_feature(onehot, requirements):

    mask = np.ones(
        len(onehot), dtype=bool
    )

    for position, allowed in requirements.items():

        j = COORD_TO_INDEX[position]

        base_indices = [
            int(np.flatnonzero(BASES == b)[0])
            for b in allowed
        ]

        present = onehot[:, j, base_indices].sum(
            axis=1
        )

        mask &= present > 0.5

    return mask


def save_table(rows, path):

    df = (
        rows
        if isinstance(rows, pd.DataFrame)
        else pd.DataFrame(rows)
    )

    temp = path.with_name(
        "." + path.name + ".tmp"
    )

    df.to_csv(
        temp,
        sep="\t",
        index=False,
        compression=(
            "gzip" if path.suffix == ".gz" else None
        )
    )

    temp.replace(path)


# ============================================================
# 3. Diagnostic CWM and PPM atlas
# ============================================================

def plot_atlas(species, sign, patterns, path):

    assert len(patterns) > 0

    # Use a common CWM scale within each species/sign atlas.

    max_positive = max(
        np.maximum(p["cwm"], 0).sum(axis=1).max()
        for p in patterns
    )

    min_negative = min(
        np.minimum(p["cwm"], 0).sum(axis=1).min()
        for p in patterns
    )

    span = max(
        max_positive - min_negative,
        1e-6
    )

    ylim = (
        min_negative - 0.07 * span,
        max_positive + 0.07 * span
    )

    temp = path.with_name(
        "." + path.name + ".tmp"
    )

    with PdfPages(temp) as pdf:

        # Three patterns per page.
        # Left = CWM; right = PPM.

        for page_start in range(
            0, len(patterns), 3
        ):

            subset = patterns[
                page_start:page_start + 3
            ]

            fig, axes = plt.subplots(
                len(subset),
                2,
                figsize=(
                    170 / 25.4,
                    (25 + 44 * len(subset)) / 25.4
                ),
                squeeze=False
            )

            for r, item in enumerate(subset):

                lo = item["core_start"]

                hi = item["core_end"]

                x = np.arange(lo + 1, hi + 1)

                for col, matrix, ylabel in [
                    (0, item["cwm"], "Contribution"),
                    (1, item["ppm"], "Probability")
                ]:

                    ax = axes[r, col]

                    frame = pd.DataFrame(
                        matrix[lo:hi],
                        index=x,
                        columns=BASES
                    )

                    logomaker.Logo(
                        frame,
                        ax=ax,
                        color_scheme=BASE_COLORS,
                        font_name="DejaVu Sans"
                    )

                    ax.set_xlim(
                        x[0] - 0.6,
                        x[-1] + 0.6
                    )

                    ticks = x[::max(1, len(x) // 6)]

                    ax.set_xticks(ticks)

                    ax.set_xlabel(
                        "Pattern position (bp)"
                    )

                    ax.set_ylabel(ylabel)

                    if col == 0:

                        ax.set_ylim(*ylim)

                        ax.axhline(
                            0,
                            color="black",
                            lw=0.5
                        )

                        ax.set_title(
                            f'{item["name"]} | '
                            f'n = {item["n_seqlets"]} | '
                            f'CWM',
                            fontsize=8,
                            loc="left"
                        )

                    else:

                        ax.set_ylim(0, 1.02)

                        ax.set_yticks(
                            [0, 0.5, 1]
                        )

                        ax.set_title(
                            f'{item["name"]} | PPM',
                            fontsize=8,
                            loc="left"
                        )

                    ax.tick_params(
                        length=2,
                        width=0.6,
                        labelsize=7
                    )

            fig.suptitle(
                f'{SPECIES_NAMES[species]} | '
                f'{sign.capitalize()} patterns',
                fontsize=10,
                fontstyle="italic",
                color=SPECIES_COLORS[species]
            )

            fig.tight_layout(
                rect=(0, 0, 1, 0.95),
                h_pad=2.0,
                w_pad=1.5
            )

            pdf.savefig(fig)

            plt.close(fig)

    temp.replace(path)


# ============================================================
# 4. Analyze one species
# ============================================================

def analyze_species(species):

    print(
        f"\n===== {species} =====",
        flush=True
    )

    src = MODISCO / species

    out = OUT / species

    out.mkdir(exist_ok=True)

    h5_path = src / "tfmodisco_results.h5"

    meta_path = src / "input_sequences.tsv.gz"

    input_path = (
        INPUT / f"{species}_tfmodisco_inputs.npz"
    )

    qc = pd.read_csv(
        src / "tfmodisco_qc_summary.tsv",
        sep="\t"
    ).iloc[0]

    assert qc["status"] == "PASS"

    hashes = {
        h5_path: qc["result_h5_sha256"],
        meta_path: qc["input_metadata_sha256"],
        input_path: qc["source_input_sha256"]
    }

    for path, digest in hashes.items():

        assert sha256(path) == digest, path

    metadata = pd.read_csv(
        meta_path,
        sep="\t",
        dtype={"pair_id": str}
    )

    source_summary = pd.read_csv(
        src / "pattern_summary.tsv",
        sep="\t"
    )

    source_seqlets = pd.read_csv(
        src / "seqlet_metadata.tsv.gz",
        sep="\t",
        dtype={"pair_id": str}
    )

    n = EXPECTED[species]["test_sequences"]

    assert len(metadata) == n

    np.testing.assert_array_equal(
        metadata["example_idx"],
        np.arange(n)
    )

    order = metadata[
        "original_input_idx"
    ].to_numpy(dtype=int)

    np.testing.assert_array_equal(
        np.sort(order),
        np.arange(n)
    )

    with np.load(
        input_path,
        allow_pickle=False
    ) as data:

        X = np.ascontiguousarray(
            data["onehot"][order].transpose(0, 2, 1)
        )

        H = np.ascontiguousarray(
            data["mean_hypothetical_contribs"][
                order
            ].transpose(0, 2, 1)
        )

        np.testing.assert_array_equal(
            data["pair_id"][order],
            metadata["pair_id"].to_numpy(dtype=str)
        )

        np.testing.assert_array_equal(
            data["label"][order],
            metadata["label"]
        )

        np.testing.assert_array_equal(
            data["sequence_101bp"][order],
            metadata["sequence_101bp"].to_numpy(
                dtype=str
            )
        )

        np.testing.assert_array_equal(
            data["coordinates"], COORDINATES
        )

        np.testing.assert_array_equal(
            data["bases"], BASES
        )

    assert X.shape == H.shape == (n, 101, 4)

    assert np.isfinite(H).all()

    assert np.isin(X, [0, 1]).all()

    assert (X.sum(axis=2) == 1).all()

    observed = X * H

    labels = metadata["label"].to_numpy(
        dtype=int
    )

    assert set(labels) == {0, 1}

    assert np.sum(labels == 0) == n // 2

    assert np.sum(labels == 1) == n // 2

    assert not metadata.duplicated(
        ["pair_id", "label"]
    ).any()

    decoded = np.asarray([
        "".join(row)
        for row in BASES[X.argmax(axis=2)]
    ])

    np.testing.assert_array_equal(
        decoded,
        metadata["sequence_101bp"].to_numpy(dtype=str)
    )

    # Map each sequence to its matched opposite class.

    lookup = {
        (row.pair_id, int(row.label)):
            int(row.example_idx)
        for row in metadata.itertuples(index=False)
    }

    opposite = np.asarray([
        lookup[(row.pair_id, 1 - int(row.label))]
        for row in metadata.itertuples(index=False)
    ])

    np.testing.assert_array_equal(
        opposite[opposite],
        np.arange(n)
    )

    feature_masks = {
        name: match_feature(X, requirements)
        for name, requirements
        in FEATURES[species].items()
    }

    summary_rows = []
    matrix_rows = []
    feature_rows = []
    anchored_rows = []
    peak_rows = []
    core_seqlet_rows = []

    plot_data = {
        "positive": [],
        "negative": []
    }

    with h5py.File(h5_path, "r") as h:

        assert int(h.attrs["window_size"]) == 101

        for sign, group_name in [
            ("positive", "pos_patterns"),
            ("negative", "neg_patterns")
        ]:

            group = h[group_name]

            assert len(group) == EXPECTED[species][sign]

            names = sorted(
                group.keys(),
                key=lambda x: int(x.split("_")[-1])
            )

            for name in names:

                p = group[name]

                cwm = p["contrib_scores"][:]

                ppm = p["sequence"][:]

                hcwm = p["hypothetical_contribs"][:]

                assert (
                    cwm.shape == ppm.shape == hcwm.shape
                    == (50, 4)
                )

                assert np.isfinite(cwm).all()
                assert np.isfinite(ppm).all()
                assert np.isfinite(hcwm).all()

                assert (ppm >= -1e-7).all()

                np.testing.assert_allclose(
                    ppm.sum(axis=1),
                    1,
                    atol=1e-5,
                    rtol=0
                )

                weights = np.abs(cwm).sum(
                    axis=1,
                    dtype=np.float64
                )

                lo, hi, retained = shortest_core(
                    weights, CORE_FRACTION
                )

                lo80, hi80, retained80 = shortest_core(
                    weights, 0.80
                )

                peak = int(np.argmax(weights))

                s = p["seqlets"]

                idx = s["example_idx"][:].astype(int)

                starts = s["start"][:].astype(int)

                ends = s["end"][:].astype(int)

                assert len(idx) == len(starts) == len(ends)

                assert len(idx) == int(s["n_seqlets"][0])

                assert not s["is_revcomp"][:].any()

                assert ((idx >= 0) & (idx < n)).all()

                assert (starts >= 0).all()

                assert (ends <= 101).all()

                assert ((ends - starts) == 50).all()

                ns = len(idx)

                assert ns >= 20

                old = source_summary.loc[
                    source_summary["metacluster"].eq(sign)
                    & source_summary["pattern"].eq(name)
                ]

                assert len(old) == 1

                assert int(old.iloc[0]["n_seqlets"]) == ns

                old_seqlets = source_seqlets.loc[
                    source_seqlets["metacluster"].eq(sign)
                    & source_seqlets["pattern"].eq(name)
                ]

                # Compare actual membership and coordinates.

                expected_membership = sorted(
                    zip(idx, starts, ends)
                )

                recorded_membership = sorted(zip(
                    old_seqlets["example_idx"],
                    old_seqlets["start_index_0based"],
                    old_seqlets["end_index_exclusive"]
                ))

                assert (
                    expected_membership
                    == recorded_membership
                )

                offsets = (
                    starts[:, None]
                    + np.arange(50)[None, :]
                )

                np.testing.assert_array_equal(
                    s["sequence"][:],
                    X[idx[:, None], offsets, :]
                )

                np.testing.assert_array_equal(
                    s["hypothetical_contribs"][:],
                    H[idx[:, None], offsets, :]
                )

                np.testing.assert_array_equal(
                    s["contrib_scores"][:],
                    observed[idx[:, None], offsets, :]
                )

                # Core coordinates in original 101-bp input.

                core_start = starts + lo

                core_end = starts + hi

                peak_idx = starts + peak

                peak_coords = COORDINATES[peak_idx]

                mode_peak, mode_peak_pct = mode_int(
                    peak_coords
                )

                unique_idx = np.unique(idx)

                pause_idx = unique_idx[
                    labels[unique_idx] == 1
                ]

                nonpause_idx = unique_idx[
                    labels[unique_idx] == 0
                ]

                for k, seq_idx in enumerate(idx):

                    core_seqlet_rows.append({
                        "species": species,
                        "metacluster": sign,
                        "pattern": name,
                        "example_idx": int(seq_idx),
                        "pair_id": metadata.iloc[
                            seq_idx
                        ]["pair_id"],
                        "label": int(labels[seq_idx]),
                        "core_start_coordinate": int(
                            COORDINATES[core_start[k]]
                        ),
                        "core_end_coordinate": int(
                            COORDINATES[core_end[k] - 1]
                        ),
                        "peak_coordinate": int(
                            peak_coords[k]
                        )
                    })

                for coord in COORDINATES:

                    count = int(
                        (peak_coords == coord).sum()
                    )

                    peak_rows.append({
                        "species": species,
                        "metacluster": sign,
                        "pattern": name,
                        "peak_coordinate": int(coord),
                        "n_seqlets": count,
                        "percentage": 100 * count / ns
                    })

                summary_rows.append({
                    "species": species,
                    "metacluster": sign,
                    "pattern": name,
                    "n_seqlets": ns,
                    "n_unique_input_sequences":
                        len(unique_idx),
                    "pause_sequences": len(pause_idx),
                    "nonpause_sequences":
                        len(nonpause_idx),
                    "pause_seqlet_pct": percentage(
                        labels[idx] == 1
                    ),
                    "full_length_bp": 50,
                    "core_start_pattern_1based": lo + 1,
                    "core_end_pattern_1based": hi,
                    "core_length_bp": hi - lo,
                    "core_contribution_fraction": retained,
                    "core80_length_bp": hi80 - lo80,
                    "core80_start_1based": lo80 + 1,
                    "core80_end_1based": hi80,
                    "core80_fraction": retained80,
                    "full_consensus": consensus(ppm),
                    "core_consensus": consensus(ppm[lo:hi]),
                    "peak_pattern_position": peak + 1,
                    "modal_peak_pause_coordinate": mode_peak,
                    "modal_peak_pct": mode_peak_pct,
                    "core_covers_m1_pct": percentage(
                        (core_start <= COORD_TO_INDEX[-1])
                        & (core_end > COORD_TO_INDEX[-1])
                    ),
                    "core_covers_p1_pct": percentage(
                        (core_start <= COORD_TO_INDEX[1])
                        & (core_end > COORD_TO_INDEX[1])
                    ),
                    "cwm_sum": float(cwm.sum())
                })

                # Save all original 50-bp matrices,
                # not just the trimmed core.

                for j in range(50):

                    for b, base in enumerate(BASES):

                        matrix_rows.append({
                            "species": species,
                            "metacluster": sign,
                            "pattern": name,
                            "pattern_position": j + 1,
                            "nucleotide": base,
                            "CWM": float(cwm[j, b]),
                            "PPM": float(ppm[j, b]),
                            "HCWM": float(hcwm[j, b]),
                            "in_core90": lo <= j < hi,
                            "in_core80": lo80 <= j < hi80
                        })

                # ============================================
                # 4.1 Known motif / feature comparisons
                # ============================================

                # Calculate separately for true Pause and
                # Nonpause members. Deduplicate input records.

                for true_label in [1, 0]:

                    members = unique_idx[
                        labels[unique_idx] == true_label
                    ]

                    reference = np.flatnonzero(
                        labels == true_label
                    )

                    controls = opposite[members]

                    for feature, requirements in (
                        FEATURES[species].items()
                    ):

                        mask = feature_masks[feature]

                        positions = np.asarray([
                            COORD_TO_INDEX[p]
                            for p in requirements
                        ])

                        # All specified positions must lie
                        # within the same seqlet core.

                        covered = (
                            (core_start[:, None] <= positions)
                            & (core_end[:, None] > positions)
                        ).all(axis=1)

                        covered_idx = np.unique(
                            idx[
                                covered
                                & (labels[idx] == true_label)
                            ]
                        )

                        core_matches = covered_idx[
                            mask[covered_idx]
                        ]

                        if len(core_matches):

                            matched_contributions = observed[
                                core_matches[:, None],
                                positions[None, :],
                                :
                            ].sum(axis=2)

                            mean_core_contribution = float(
                                matched_contributions.sum(
                                    axis=1
                                ).mean()
                            )

                        else:

                            mean_core_contribution = np.nan

                        feature_rows.append({
                            "species": species,
                            "metacluster": sign,
                            "pattern": name,
                            "true_label": true_label,
                            "feature": feature,
                            "n_members": len(members),
                            "n_full_matches": int(
                                mask[members].sum()
                            ),
                            "full_match_pct":
                                percentage(mask[members]),
                            "matched_control_pct":
                                percentage(mask[controls]),
                            "same_class_test_pct":
                                percentage(mask[reference]),
                            "n_core_covered":
                                len(covered_idx),
                            "core_coverage_pct": (
                                100 * len(covered_idx)
                                / len(members)
                                if len(members)
                                else np.nan
                            ),
                            "n_core_matches":
                                len(core_matches),
                            "core_match_pct_among_covered":
                                percentage(
                                    mask[covered_idx]
                                ),
                            "mean_signed_contribution_at_"
                            "matched_feature_positions":
                                mean_core_contribution
                        })

                    # ========================================
                    # 4.2 Pause-coordinate nucleotide profiles
                    # ========================================

                    for j, coord in enumerate(COORDINATES):

                        covered_idx = np.unique(
                            idx[
                                (core_start <= j)
                                & (core_end > j)
                                & (labels[idx] == true_label)
                            ]
                        )

                        for b, base in enumerate(BASES):

                            selected = covered_idx[
                                X[covered_idx, j, b] == 1
                            ]

                            if len(selected):

                                contribution = float(
                                    observed[
                                        selected, j, b
                                    ].mean()
                                )

                            else:

                                contribution = np.nan

                            anchored_rows.append({
                                "species": species,
                                "metacluster": sign,
                                "pattern": name,
                                "true_label": true_label,
                                "pause_coordinate":
                                    int(coord),
                                "nucleotide": base,
                                "n_members": len(members),
                                "full_sequence_base_pct":
                                    percentage(
                                        X[members, j, b] == 1
                                    ),
                                "matched_control_base_pct":
                                    percentage(
                                        X[controls, j, b] == 1
                                    ),
                                "n_core_covered":
                                    len(covered_idx),
                                "n_core_observed_base":
                                    len(selected),
                                "mean_core_base_contribution":
                                    contribution
                            })

                plot_data[sign].append({
                    "name": name,
                    "n_seqlets": ns,
                    "core_start": lo,
                    "core_end": hi,
                    "cwm": cwm,
                    "ppm": ppm
                })

                print(
                    sign,
                    name,
                    "seqlets =", ns,
                    "core length =", hi - lo,
                    "peak =", mode_peak,
                    flush=True
                )

    # ========================================================
    # 5. Save species outputs
    # ========================================================

    summary = pd.DataFrame(summary_rows)

    features = pd.DataFrame(feature_rows)

    assert len(summary) == (
        EXPECTED[species]["positive"]
        + EXPECTED[species]["negative"]
    )

    assert len(matrix_rows) == len(summary) * 50 * 4

    assert len(core_seqlet_rows) == int(
        qc["total_retained_top_level_seqlets"]
    )

    assert summary["n_seqlets"].sum() == int(
        qc["total_retained_top_level_seqlets"]
    )

    for sign in ["positive", "negative"]:

        selected = summary.loc[
            summary["metacluster"].eq(sign)
        ]

        assert len(selected) == EXPECTED[species][sign]

        assert selected["n_seqlets"].sum() == int(
            qc[f"{sign}_retained_seqlets"]
        )

    save_table(
        summary,
        out / "pattern_characterization.tsv"
    )

    save_table(
        matrix_rows,
        out / "full_pattern_matrices.tsv.gz"
    )

    save_table(
        features,
        out / "known_feature_matches.tsv"
    )

    save_table(
        anchored_rows,
        out / "pause_coordinate_nucleotide_profiles.tsv.gz"
    )

    save_table(
        peak_rows,
        out / "peak_coordinate_distribution.tsv"
    )

    save_table(
        core_seqlet_rows,
        out / "core_seqlet_coordinates.tsv.gz"
    )

    for sign in ["positive", "negative"]:

        plot_atlas(
            species,
            sign,
            plot_data[sign],
            out / f"{sign}_CWM_PPM_atlas.pdf"
        )

    for path, digest in hashes.items():

        assert sha256(path) == digest, path

    print("\nOriginal inputs unchanged: PASS")

    print("Pattern matrix extraction: PASS")

    print("Seqlet coordinate mapping: PASS")

    print("Patterns analyzed:", len(summary))

    print("Species characterization: PASS")

    return summary, features


# ============================================================
# 6. Main
# ============================================================

def main():

    configuration = {
        "analysis": "pattern_characterization",
        "core_definition":
            "shortest_contiguous_interval",
        "core_fraction": CORE_FRACTION,
        "sensitivity_core_fraction": 0.80,
        "consensus_minimum_probability": 0.50,
        "known_features": FEATURES,
        "coordinate_convention":
            "-1 RNA 3prime end; +1 incoming base; no zero"
    }

    (OUT / "characterization_parameters.json").write_text(
        json.dumps(configuration, indent=2) + "\n"
    )

    all_summaries = []

    all_features = []

    for species in ["ecoli", "bsub"]:

        summary, features = analyze_species(species)

        all_summaries.append(summary)

        all_features.append(features)

    summary = pd.concat(
        all_summaries,
        ignore_index=True
    )

    features = pd.concat(
        all_features,
        ignore_index=True
    )

    assert len(summary) == 55

    assert (
        summary["metacluster"] == "positive"
    ).sum() == 34

    assert (
        summary["metacluster"] == "negative"
    ).sum() == 21

    save_table(
        summary,
        OUT / "all_pattern_characterization.tsv"
    )

    save_table(
        features,
        OUT / "all_known_feature_matches.tsv"
    )

    # Primary analysis:
    # positive patterns and their true Pause members.

    positive_pause = features.loc[
        features["metacluster"].eq("positive")
        & features["true_label"].eq(1)
    ].copy()

    save_table(
        positive_pause,
        OUT / "positive_pause_known_features.tsv"
    )

    print("\n===== FINAL SUMMARY =====")

    print(
        summary.groupby(
            ["species", "metacluster"]
        ).size().to_string()
    )

    print(
        "\nTotal patterns:",
        len(summary)
    )

    print("Positive patterns: 34")
    print("Negative patterns: 21")

    print("All original 50-bp matrices retained.")

    print("No model retraining.")
    print("No attribution recalculation.")
    print("No TF-MoDISco reclustering.")

    print(
        "TF-MoDISco PATTERN CHARACTERIZATION PASS"
    )


if __name__ == "__main__":

    main()
