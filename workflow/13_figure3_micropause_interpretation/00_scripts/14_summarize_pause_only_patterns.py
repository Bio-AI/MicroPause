#!/usr/bin/env python
# Required Conda environment: tfmodisco
#SBATCH --job-name=mp_pause_pattern
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=workflow/13_figure3_micropause_interpretation/10_tfmodisco_pause_only_pattern_analysis/00_logs/14_summarize_pause_only_patterns_%j.log
#SBATCH --open-mode=truncate

import os
import sys

sys.dont_write_bytecode = True

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import runpy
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

ALL_TEST = ROOT / "07_tfmodisco_results"

PAUSE_ONLY = ROOT / "09_tfmodisco_pause_only_results"

OUT = ROOT / "10_tfmodisco_pause_only_pattern_analysis"

EXPECTED = {
    "ecoli": {
        "test_sequences": 28588,
        "pause_sequences": 14294,
        "patterns": 16,
        "retained_seqlets": 4334
    },
    "bsub": {
        "test_sequences": 8268,
        "pause_sequences": 4134,
        "patterns": 11,
        "retained_seqlets": 1124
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

BASES = np.asarray(list("ACGT"))

COORDINATES = np.r_[-51:0, 1:51]

COORD_TO_INDEX = {
    int(c): i for i, c in enumerate(COORDINATES)
}


# ============================================================
# 2. Reuse validated functions
# ============================================================

helpers = runpy.run_path(
    str(ROOT / "00_scripts/12_summarize_tfmodisco_patterns.py")
)

sha256 = helpers["sha256"]

shortest_core = helpers["shortest_core"]

consensus = helpers["consensus"]

mode_int = helpers["mode_int"]

percentage = helpers["percentage"]

match_feature = helpers["match_feature"]

save_table = helpers["save_table"]

FEATURES = helpers["FEATURES"]

CORE_FRACTION = helpers["CORE_FRACTION"]

assert CORE_FRACTION == 0.90

qc_helpers = runpy.run_path(
    str(ROOT / "00_scripts/10_test_tfmodisco.py")
)

inspect_hdf5 = qc_helpers["inspect_hdf5"]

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
# 3. CWM-only diagnostic PDF
# ============================================================

def plot_cwm_atlas(species, patterns, path):

    # Common y-axis scale within each species.

    ymax = max(
        np.maximum(p["cwm"], 0).sum(axis=1).max()
        for p in patterns
    )

    ymin = min(
        np.minimum(p["cwm"], 0).sum(axis=1).min()
        for p in patterns
    )

    span = ymax - ymin

    assert span > 0

    ylim = (
        ymin - 0.06 * span,
        ymax + 0.06 * span
    )

    temp = path.with_name("." + path.name + ".tmp")

    with PdfPages(temp) as pdf:

        # Three CWM logos per page.

        for page_start in range(0, len(patterns), 3):

            subset = patterns[page_start:page_start + 3]

            fig, axes = plt.subplots(
                len(subset),
                1,
                figsize=(
                    170 / 25.4,
                    (25 + 40 * len(subset)) / 25.4
                ),
                squeeze=False
            )

            for ax, item in zip(axes[:, 0], subset):

                lo = item["core_start"]

                hi = item["core_end"]

                x = np.arange(lo + 1, hi + 1)

                frame = pd.DataFrame(
                    item["cwm"][lo:hi],
                    index=x,
                    columns=BASES
                )

                logomaker.Logo(
                    frame,
                    ax=ax,
                    color_scheme=BASE_COLORS,
                    font_name="DejaVu Sans"
                )

                ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)

                ax.set_ylim(*ylim)

                ax.axhline(0, color="black", lw=0.5)

                ax.set_xticks(x[::5])

                ax.set_xlabel("Pattern position (bp)")

                ax.set_ylabel("Contribution")

                ax.set_title(
                    f'{item["name"]} | '
                    f'n = {item["n_seqlets"]:,} | '
                    f'Modal peak: {item["modal_peak"]:+d} '
                    f'({item["modal_peak_pct"]:.1f}%)',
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
                'Pause-only positive patterns',
                fontsize=10,
                color=SPECIES_COLORS[species]
            )

            fig.tight_layout(
                rect=(0, 0, 1, 0.95),
                h_pad=2.0
            )

            pdf.savefig(fig)

            plt.close(fig)

    temp.replace(path)


# ============================================================
# 4. Analyze Pause-only patterns
# ============================================================

def analyze_species(species):

    print(f"\n===== {species} =====", flush=True)

    expected = EXPECTED[species]

    src = PAUSE_ONLY / species

    out = OUT / species

    out.mkdir(exist_ok=True)

    h5_path = src / "pause_only_tfmodisco_results.h5"

    meta_path = src / "pause_only_input_sequences.tsv.gz"

    input_path = INPUT / f"{species}_tfmodisco_inputs.npz"

    all_test_h5 = ALL_TEST / species / "tfmodisco_results.h5"

    qc = pd.read_csv(
        src / "pause_only_tfmodisco_qc_summary.tsv",
        sep="\t"
    ).iloc[0]

    assert qc["status"] == "PASS"

    assert qc["analysis"] == "pause_only"

    assert qc["nonpause_sequences"] == 0

    assert qc["pause_sequences"] == expected["pause_sequences"]

    assert qc["positive_patterns"] == expected["patterns"]

    assert qc["negative_patterns"] == 0

    protected = {
        h5_path: qc["result_h5_sha256"],
        meta_path: qc["input_metadata_sha256"],
        input_path: qc["source_input_sha256"],
        all_test_h5: qc["all_test_h5_sha256"]
    }

    for path, digest in protected.items():

        assert sha256(path) == digest, path

    metadata = pd.read_csv(
        meta_path,
        sep="\t",
        dtype={"pair_id": str}
    )

    assert len(metadata) == expected["pause_sequences"]

    assert metadata["label"].eq(1).all()

    assert metadata["pair_id"].is_unique

    np.testing.assert_array_equal(
        metadata["example_idx"],
        np.arange(len(metadata))
    )

    order = metadata[
        "original_input_idx"
    ].to_numpy(dtype=int)

    assert len(np.unique(order)) == len(metadata)

    # Read the original full test attribution matrix.
    # Nonpause sequences are used only as matched controls.
    # No Nonpause sequence enters pattern discovery.

    with np.load(input_path, allow_pickle=False) as data:

        X = np.ascontiguousarray(
            data["onehot"].transpose(0, 2, 1)
        )

        H = np.ascontiguousarray(
            data["mean_hypothetical_contribs"].transpose(0, 2, 1)
        )

        labels = data["label"]

        pair_ids = data["pair_id"].astype(str)

        np.testing.assert_array_equal(
            labels[order], metadata["label"]
        )

        np.testing.assert_array_equal(
            pair_ids[order],
            metadata["pair_id"].to_numpy(dtype=str)
        )

        np.testing.assert_array_equal(
            data["sequence_101bp"][order],
            metadata["sequence_101bp"].to_numpy(dtype=str)
        )

        np.testing.assert_array_equal(
            data["coordinates"], COORDINATES
        )

        np.testing.assert_array_equal(
            data["bases"], BASES
        )

        np.testing.assert_array_equal(
            data["seeds"], [1, 2, 3]
        )

    assert X.shape == H.shape == (
        expected["test_sequences"], 101, 4
    )

    assert np.isfinite(H).all()

    assert np.isin(X, [0, 1]).all()

    assert (X.sum(axis=2) == 1).all()

    assert np.sum(labels == 1) == len(metadata)

    assert np.sum(labels == 0) == len(metadata)

    np.testing.assert_array_equal(
        np.sort(order),
        np.flatnonzero(labels == 1)
    )

    # Revalidate HDF5 seqlet identities and contributions.

    checked_patterns, checked_seqlets, checked_entries = (
        inspect_hdf5(
            h5_path,
            np.ascontiguousarray(X[order]),
            np.ascontiguousarray(H[order]),
            metadata
        )
    )

    assert len(checked_patterns) == expected["patterns"]

    assert len(checked_seqlets) == expected["retained_seqlets"]

    assert checked_seqlets["label"].eq(1).all()

    assert checked_entries > 0

    old_seqlets = pd.read_csv(
        src / "pause_only_seqlet_metadata.tsv.gz",
        sep="\t",
        dtype={"pair_id": str}
    )

    membership_columns = [
        "metacluster",
        "pattern",
        "example_idx",
        "original_input_idx",
        "start_index_0based",
        "end_index_exclusive"
    ]

    pd.testing.assert_frame_equal(
        checked_seqlets[membership_columns]
        .sort_values(membership_columns)
        .reset_index(drop=True),

        old_seqlets[membership_columns]
        .sort_values(membership_columns)
        .reset_index(drop=True),

        check_dtype=False
    )

    print("Input and HDF5 mapping: PASS")

    # Matched Nonpause controls.

    negative_lookup = {
        pair_ids[i]: i
        for i in np.flatnonzero(labels == 0)
    }

    assert len(negative_lookup) == len(metadata)

    pause_reference = np.flatnonzero(labels == 1)

    feature_masks = {
        name: match_feature(X, requirements)
        for name, requirements in FEATURES[species].items()
    }

    observed = X * H

    summary_rows = []
    matrix_rows = []
    feature_rows = []
    coordinate_rows = []
    plot_data = []

    with h5py.File(h5_path, "r") as h:

        assert int(h.attrs["window_size"]) == 101

        group = h["pos_patterns"]

        assert len(group) == expected["patterns"]

        if "neg_patterns" in h:

            assert len(h["neg_patterns"]) == 0

        names = sorted(
            group.keys(),
            key=lambda x: int(x.split("_")[-1])
        )

        for name in names:

            p = group[name]

            cwm = p["contrib_scores"][:]

            ppm = p["sequence"][:]

            hcwm = p["hypothetical_contribs"][:]

            assert cwm.shape == ppm.shape == hcwm.shape == (50, 4)

            assert np.isfinite(cwm).all()
            assert np.isfinite(ppm).all()
            assert np.isfinite(hcwm).all()

            np.testing.assert_allclose(
                ppm.sum(axis=1),
                1,
                atol=1e-5,
                rtol=0
            )

            # Same core definition as the All-test analysis.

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

            assert not s["is_revcomp"][:].any()

            assert ((ends - starts) == 50).all()

            ns = len(idx)

            assert ns >= 20

            assert len(np.unique(idx)) == ns

            # Map Pause-only indices back to original input.

            members = order[idx]

            assert (labels[members] == 1).all()

            controls = np.asarray([
                negative_lookup[pair_ids[i]]
                for i in members
            ])

            assert (labels[controls] == 0).all()

            core_start = starts + lo

            core_end = starts + hi

            peak_coords = COORDINATES[starts + peak]

            modal_peak, modal_peak_pct = mode_int(
                peak_coords
            )

            summary_rows.append({
                "species": species,
                "analysis": "pause_only",
                "pattern": name,
                "n_seqlets": ns,
                "n_unique_input_sequences": len(members),
                "core_length_bp": hi - lo,
                "core_start_pattern_1based": lo + 1,
                "core_end_pattern_1based": hi,
                "core_contribution_fraction": retained,
                "core80_length_bp": hi80 - lo80,
                "core80_fraction": retained80,
                "core_consensus": consensus(ppm[lo:hi]),
                "full_consensus": consensus(ppm),
                "modal_peak_pause_coordinate": modal_peak,
                "modal_peak_pct": modal_peak_pct,
                "core_covers_p1_pct": percentage(
                    (core_start <= COORD_TO_INDEX[1])
                    & (core_end > COORD_TO_INDEX[1])
                ),
                "cwm_sum": float(cwm.sum())
            })

            for k, original_idx in enumerate(members):

                coordinate_rows.append({
                    "species": species,
                    "pattern": name,
                    "original_input_idx": int(original_idx),
                    "pair_id": pair_ids[original_idx],
                    "core_start_coordinate": int(
                        COORDINATES[core_start[k]]
                    ),
                    "core_end_coordinate": int(
                        COORDINATES[core_end[k] - 1]
                    ),
                    "peak_coordinate": int(peak_coords[k])
                })

            # Retain all original matrices.

            for j in range(50):

                for b, base in enumerate(BASES):

                    matrix_rows.append({
                        "species": species,
                        "pattern": name,
                        "pattern_position": j + 1,
                        "nucleotide": base,
                        "CWM": float(cwm[j, b]),
                        "PPM": float(ppm[j, b]),
                        "HCWM": float(hcwm[j, b]),
                        "in_core90": lo <= j < hi,
                        "in_core80": lo80 <= j < hi80
                    })

            # Compare exactly the same known features
            # used in the All-test characterization.

            for feature, requirements in FEATURES[species].items():

                mask = feature_masks[feature]

                positions = np.asarray([
                    COORD_TO_INDEX[pos]
                    for pos in requirements
                ])

                covered = (
                    (core_start[:, None] <= positions)
                    & (core_end[:, None] > positions)
                ).all(axis=1)

                covered_members = members[covered]

                core_matches = covered_members[
                    mask[covered_members]
                ]

                if len(core_matches):

                    contribution = float(
                        observed[
                            core_matches[:, None],
                            positions[None, :],
                            :
                        ].sum(axis=2).sum(axis=1).mean()
                    )

                else:

                    contribution = np.nan

                feature_rows.append({
                    "species": species,
                    "analysis": "pause_only",
                    "pattern": name,
                    "feature": feature,
                    "n_members": ns,
                    "n_full_matches": int(mask[members].sum()),
                    "full_match_pct": percentage(mask[members]),
                    "matched_control_pct": percentage(mask[controls]),
                    "same_class_test_pct": percentage(
                        mask[pause_reference]
                    ),
                    "n_core_covered": len(covered_members),
                    "core_coverage_pct": percentage(covered),
                    "n_core_matches": len(core_matches),
                    "core_match_pct_among_covered": percentage(
                        mask[covered_members]
                    ),
                    "mean_signed_contribution_at_matched_feature_positions":
                        contribution
                })

            plot_data.append({
                "name": name,
                "n_seqlets": ns,
                "core_start": lo,
                "core_end": hi,
                "modal_peak": modal_peak,
                "modal_peak_pct": modal_peak_pct,
                "cwm": cwm
            })

            print(
                name,
                "seqlets =", ns,
                "core length =", hi - lo,
                "consensus =", consensus(ppm[lo:hi]),
                "modal peak =", modal_peak,
                flush=True
            )

    summary = pd.DataFrame(summary_rows)

    features = pd.DataFrame(feature_rows)

    assert len(summary) == expected["patterns"]

    assert summary["n_seqlets"].sum() == expected["retained_seqlets"]

    assert len(matrix_rows) == expected["patterns"] * 50 * 4

    assert len(coordinate_rows) == expected["retained_seqlets"]

    save_table(
        summary,
        out / "pause_only_pattern_characterization.tsv"
    )

    save_table(
        features,
        out / "pause_only_known_feature_matches.tsv"
    )

    save_table(
        matrix_rows,
        out / "pause_only_full_pattern_matrices.tsv.gz"
    )

    save_table(
        coordinate_rows,
        out / "pause_only_core_seqlet_coordinates.tsv.gz"
    )

    plot_cwm_atlas(
        species,
        plot_data,
        out / "pause_only_CWM_atlas.pdf"
    )

    for path, digest in protected.items():

        assert sha256(path) == digest, path

    print("Original files unchanged: PASS")

    print("Pattern characterization: PASS")

    return summary, features


# ============================================================
# 5. Main
# ============================================================

def main():

    summaries = []

    features = []

    for species in ["ecoli", "bsub"]:

        s, f = analyze_species(species)

        summaries.append(s)

        features.append(f)

    summary = pd.concat(
        summaries,
        ignore_index=True
    )

    feature_table = pd.concat(
        features,
        ignore_index=True
    )

    assert len(summary) == 27

    assert summary["n_seqlets"].sum() == 5458

    save_table(
        summary,
        OUT / "all_pause_only_pattern_characterization.tsv"
    )

    save_table(
        feature_table,
        OUT / "all_pause_only_known_feature_matches.tsv"
    )

    print("\n===== FINAL SUMMARY =====")

    print(
        summary.groupby("species")["pattern"]
        .count()
        .to_string()
    )

    print("Total patterns: 27")

    print("Total retained seqlets: 5458")

    print("CWM-only diagnostic PDFs generated.")

    print("PPM and HCWM retained as numerical matrices.")

    print("No model retraining.")

    print("No attribution recalculation.")

    print("No TF-MoDISco reclustering.")

    print("PAUSE-ONLY PATTERN CHARACTERIZATION PASS")


if __name__ == "__main__":

    main()
