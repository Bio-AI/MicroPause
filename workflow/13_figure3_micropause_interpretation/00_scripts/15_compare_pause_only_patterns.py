#!/usr/bin/env python
# Required Conda environment: tfmodisco
#SBATCH --job-name=mp_pattern_cmp
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=workflow/13_figure3_micropause_interpretation/11_tfmodisco_pause_only_pattern_comparison/00_logs/15_compare_pause_only_patterns_%j.log
#SBATCH --open-mode=truncate

import os
import sys

sys.dont_write_bytecode = True

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import h5py


# ============================================================
# 1. Configuration
# ============================================================

ROOT = (Path(__file__).resolve().parents[2] / '13_figure3_micropause_interpretation')

INPUT = ROOT / "05_tfmodisco_inputs"

MODISCO = ROOT / "09_tfmodisco_pause_only_results"

CHARACTERIZATION = (
    ROOT / "10_tfmodisco_pause_only_pattern_analysis"
)

OUT = (
    ROOT / "11_tfmodisco_pause_only_pattern_comparison"
)

FIG5_OUT = OUT / "figure5_candidate_feature_checks"

EXPECTED = {
    "ecoli": {
        "test_sequences": 28588,
        "pause_sequences": 14294,
        "patterns": 16,
        "seqlets": 4334
    },
    "bsub": {
        "test_sequences": 8268,
        "pause_sequences": 4134,
        "patterns": 11,
        "seqlets": 1124
    }
}

BASES = np.asarray(list("ACGT"))

COORDINATES = np.r_[-51:0, 1:51]

COORD_TO_INDEX = {
    int(c): i
    for i, c in enumerate(COORDINATES)
}

BASE_TO_INDEX = {
    b: i
    for i, b in enumerate(BASES)
}

CORE_COORDINATES = np.r_[-15:0, 1:16]

REGIONS = {
    "full_core": np.r_[-15:0, 1:16],
    "upstream": np.arange(-11, -5),
    "pause_center": np.r_[-5:0, 1:6]
}

# Descriptive coverage requirement.
# Not a biological motif significance threshold.

MIN_COVERAGE = 0.90

# Figure 5 candidate features.
# These are NOT used for selecting Figure 3 shared patterns.

CANDIDATE = {
    -9: "G",
    -8: "G",
    -2: "T",
    -1: "G"
}

CANDIDATE_FEATURES = {
    "G_m9": {-9: "G"},
    "G_m8": {-8: "G"},
    "T_m2": {-2: "T"},
    "G_m1": {-1: "G"},
    "GGNNNNNTG": CANDIDATE
}


# ============================================================
# 2. Reuse validated helpers
# ============================================================

helpers = runpy.run_path(
    str(
        ROOT
        / "00_scripts"
        / "12_summarize_tfmodisco_patterns.py"
    )
)

sha256 = helpers["sha256"]

shortest_core = helpers["shortest_core"]

percentage = helpers["percentage"]

save_table = helpers["save_table"]

assert helpers["CORE_FRACTION"] == 0.90


# ============================================================
# 3. Similarity functions
# ============================================================

def cosine_similarity(a, b):

    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()

    assert np.isfinite(a).all()
    assert np.isfinite(b).all()

    denominator = (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    if denominator <= 1e-12:

        return np.nan

    return float(
        np.clip(
            np.dot(a, b) / denominator,
            -1.0,
            1.0
        )
    )


def pearson_similarity(a, b):

    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()

    return cosine_similarity(
        a - a.mean(),
        b - b.mean()
    )


def ppm_similarity(a, b):

    # 1 - mean total variation distance.
    # Range: 0 to 1.

    distance = (
        0.5 * np.abs(a - b).sum(axis=1)
    )

    return float(1.0 - distance.mean())


def match_feature(X, requirements):

    matched = np.ones(
        len(X), dtype=bool
    )

    for coord, base in requirements.items():

        j = COORD_TO_INDEX[coord]

        b = BASE_TO_INDEX[base]

        matched &= X[:, j, b] == 1

    return matched


def top_positive_features(matrix, coords, top_n=6):

    features = []

    for j, coord in enumerate(coords):

        for b, base in enumerate(BASES):

            value = float(matrix[j, b])

            if np.isfinite(value) and value > 0:

                features.append(
                    (value, f"{int(coord):+d}{base}")
                )

    features.sort(reverse=True)

    return ";".join(
        f"{name}:{value:.3f}"
        for value, name in features[:top_n]
    )


def shared_positive_features(a, b, coords, top_n=5):

    # Rank contributions that are positive in both
    # models at the same coordinate and nucleotide.
    # Normalize each matrix before ranking.

    a = np.maximum(a, 0)
    b = np.maximum(b, 0)

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if min(norm_a, norm_b) <= 1e-12:

        return ""

    joint = np.sqrt(
        (a / norm_a) * (b / norm_b)
    )

    features = []

    for j, coord in enumerate(coords):

        for k, base in enumerate(BASES):

            score = float(joint[j, k])

            if score > 0:

                features.append(
                    (score, f"{int(coord):+d}{base}")
                )

    features.sort(reverse=True)

    return ";".join(
        name for _, name in features[:top_n]
    )


# ============================================================
# 4. Extract pause-coordinate anchored matrices
# ============================================================

def analyze_species(species):

    print(f"\n===== {species} =====", flush=True)

    expected = EXPECTED[species]

    src = MODISCO / species

    h5_path = src / "pause_only_tfmodisco_results.h5"

    meta_path = src / "pause_only_input_sequences.tsv.gz"

    input_path = (
        INPUT / f"{species}_tfmodisco_inputs.npz"
    )

    char_path = (
        CHARACTERIZATION / species
        / "pause_only_pattern_characterization.tsv"
    )

    qc = pd.read_csv(
        src / "pause_only_tfmodisco_qc_summary.tsv",
        sep="\t"
    ).iloc[0]

    assert qc["status"] == "PASS"
    assert qc["analysis"] == "pause_only"
    assert qc["nonpause_sequences"] == 0
    assert qc["positive_patterns"] == expected["patterns"]
    assert qc["negative_patterns"] == 0

    protected = {
        h5_path: qc["result_h5_sha256"],
        meta_path: qc["input_metadata_sha256"],
        input_path: qc["source_input_sha256"],
        char_path: sha256(char_path)
    }

    for path, digest in protected.items():

        assert sha256(path) == digest, path

    metadata = pd.read_csv(
        meta_path,
        sep="\t",
        dtype={"pair_id": str}
    )

    characterization = pd.read_csv(
        char_path,
        sep="\t"
    ).set_index("pattern")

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

    with np.load(input_path, allow_pickle=False) as data:

        X = np.ascontiguousarray(
            data["onehot"].transpose(0, 2, 1)
        )

        H = np.ascontiguousarray(
            data["mean_hypothetical_contribs"]
            .transpose(0, 2, 1)
        )

        labels = data["label"]

        pair_ids = data["pair_id"].astype(str)

        np.testing.assert_array_equal(
            data["coordinates"], COORDINATES
        )

        np.testing.assert_array_equal(
            data["bases"], BASES
        )

        np.testing.assert_array_equal(
            data["seeds"], [1, 2, 3]
        )

        np.testing.assert_array_equal(
            pair_ids[order],
            metadata["pair_id"].to_numpy(dtype=str)
        )

        np.testing.assert_array_equal(
            data["sequence_101bp"][order],
            metadata["sequence_101bp"].to_numpy(dtype=str)
        )

    assert X.shape == H.shape == (
        expected["test_sequences"], 101, 4
    )

    assert np.isfinite(H).all()

    assert np.isin(X, [0, 1]).all()

    assert (X.sum(axis=2) == 1).all()

    assert (labels[order] == 1).all()

    np.testing.assert_array_equal(
        np.sort(order),
        np.flatnonzero(labels == 1)
    )

    observed = X * H

    pause_reference = np.flatnonzero(labels == 1)

    nonpause_reference = np.flatnonzero(labels == 0)

    negative_lookup = {
        pair_ids[i]: i
        for i in nonpause_reference
    }

    assert len(negative_lookup) == len(metadata)

    assert set(negative_lookup) == set(
        pair_ids[pause_reference]
    )

    feature_masks = {
        name: match_feature(X, requirements)
        for name, requirements
        in CANDIDATE_FEATURES.items()
    }

    pattern_data = {}

    matrix_rows = []

    feature_rows = []

    candidate_count_rows = []

    pattern_rows = []

    all_members = []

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

            original_cwm = p["contrib_scores"][:]

            assert original_cwm.shape == (50, 4)

            lo, hi, retained = shortest_core(
                np.abs(original_cwm).sum(
                    axis=1, dtype=np.float64
                ),
                0.90
            )

            old = characterization.loc[name]

            assert lo + 1 == int(
                old["core_start_pattern_1based"]
            )

            assert hi == int(
                old["core_end_pattern_1based"]
            )

            s = p["seqlets"]

            idx = s["example_idx"][:].astype(int)

            starts = s["start"][:].astype(int)

            ends = s["end"][:].astype(int)

            assert not s["is_revcomp"][:].any()

            assert (starts >= 0).all()

            assert (ends <= 101).all()

            assert ((ends - starts) == 50).all()

            ns = len(idx)

            assert ns == int(old["n_seqlets"])

            assert len(np.unique(idx)) == ns

            members = order[idx]

            assert (labels[members] == 1).all()

            all_members.extend(members.tolist())

            controls = np.asarray([
                negative_lookup[pair_ids[i]]
                for i in members
            ])

            assert (labels[controls] == 0).all()

            offsets = (
                starts[:, None]
                + np.arange(50)[None, :]
            )

            seqlet_sequences = s["sequence"][:]

            seqlet_cwm = s["contrib_scores"][:]

            np.testing.assert_array_equal(
                seqlet_sequences,
                X[members[:, None], offsets, :]
            )

            np.testing.assert_array_equal(
                seqlet_cwm,
                observed[members[:, None], offsets, :]
            )

            # Build anchored CWM and PPM.
            # Average all seqlets covering each coordinate.
            # Missing positions are NOT treated as zero.

            anchored_cwm = np.full(
                (len(CORE_COORDINATES), 4),
                np.nan
            )

            anchored_ppm = np.full_like(
                anchored_cwm, np.nan
            )

            coverage = np.zeros(
                len(CORE_COORDINATES)
            )

            for j, coord in enumerate(CORE_COORDINATES):

                original_j = COORD_TO_INDEX[int(coord)]

                covered = (
                    (starts <= original_j)
                    & (ends > original_j)
                )

                selected = np.flatnonzero(covered)

                n_covered = len(selected)

                coverage[j] = n_covered / ns

                if n_covered > 0:

                    local_j = (
                        original_j - starts[selected]
                    )

                    anchored_cwm[j] = (
                        seqlet_cwm[selected, local_j]
                        .mean(axis=0, dtype=np.float64)
                    )

                    anchored_ppm[j] = (
                        seqlet_sequences[selected, local_j]
                        .mean(axis=0, dtype=np.float64)
                    )

                    np.testing.assert_allclose(
                        anchored_ppm[j].sum(),
                        1,
                        atol=1e-8
                    )

                for b, base in enumerate(BASES):

                    matrix_rows.append({
                        "species": species,
                        "analysis": "pause_only",
                        "pattern": name,
                        "pause_coordinate": int(coord),
                        "nucleotide": base,
                        "n_seqlets": ns,
                        "n_covered": n_covered,
                        "coverage_pct": 100 * coverage[j],
                        "anchored_CWM": anchored_cwm[j, b],
                        "anchored_PPM": anchored_ppm[j, b]
                    })

            pattern_data[name] = {
                "n_seqlets": ns,
                "cwm": anchored_cwm,
                "ppm": anchored_ppm,
                "coverage": coverage
            }

            top_features = top_positive_features(
                anchored_cwm,
                CORE_COORDINATES
            )

            pattern_rows.append({
                "species": species,
                "pattern": name,
                "n_seqlets": ns,
                "core_length_bp": hi - lo,
                "modal_peak_pause_coordinate":
                    old["modal_peak_pause_coordinate"],
                "modal_peak_pct":
                    old["modal_peak_pct"],
                "min_coverage_pct":
                    100 * coverage.min(),
                "top_positive_features":
                    top_features
            })

            # ================================================
            # Figure 5 candidate feature checks
            # Kept separate from Figure 3 pattern similarity.
            # ================================================

            core_starts = starts + lo

            core_ends = starts + hi

            for feature, requirements in (
                CANDIDATE_FEATURES.items()
            ):

                mask = feature_masks[feature]

                positions = np.asarray([
                    COORD_TO_INDEX[c]
                    for c in requirements
                ])

                covered = (
                    (core_starts[:, None] <= positions)
                    & (core_ends[:, None] > positions)
                ).all(axis=1)

                covered_members = members[covered]

                matched_members = covered_members[
                    mask[covered_members]
                ]

                row = {
                    "species": species,
                    "pattern": name,
                    "feature": feature,
                    "n_members": ns,
                    "n_full_matches":
                        int(mask[members].sum()),
                    "full_match_pct":
                        percentage(mask[members]),
                    "matched_control_pct":
                        percentage(mask[controls]),
                    "all_pause_test_pct":
                        percentage(mask[pause_reference]),
                    "core_coverage_pct":
                        percentage(covered),
                    "n_core_matches":
                        len(matched_members),
                    "core_match_pct_among_covered":
                        percentage(mask[covered_members]),
                    "mean_signed_contribution_sum":
                        np.nan,
                    "all_feature_positions_positive_pct":
                        np.nan
                }

                for coord in CANDIDATE:

                    row[f"mean_contribution_{coord}"] = np.nan

                if len(matched_members) > 0:

                    scores = observed[
                        matched_members[:, None],
                        positions[None, :],
                        :
                    ].sum(axis=2)

                    row["mean_signed_contribution_sum"] = (
                        float(scores.sum(axis=1).mean())
                    )

                    row[
                        "all_feature_positions_positive_pct"
                    ] = percentage(
                        (scores > 0).all(axis=1)
                    )

                    for k, coord in enumerate(requirements):

                        row[f"mean_contribution_{coord}"] = (
                            float(scores[:, k].mean())
                        )

                feature_rows.append(row)

            match_counts = np.sum(
                np.column_stack([
                    feature_masks["G_m9"][members],
                    feature_masks["G_m8"][members],
                    feature_masks["T_m2"][members],
                    feature_masks["G_m1"][members]
                ]),
                axis=1
            )

            for k in range(5):

                count = int((match_counts == k).sum())

                candidate_count_rows.append({
                    "species": species,
                    "pattern": name,
                    "n_members": ns,
                    "matched_features": k,
                    "n_sequences": count,
                    "percentage": 100 * count / ns
                })

            print(
                name,
                "seqlets =", ns,
                "minimum coverage =",
                round(100 * coverage.min(), 2),
                "top positive features =",
                top_features,
                flush=True
            )

    assert len(pattern_data) == expected["patterns"]

    assert len(all_members) == expected["seqlets"]

    assert len(set(all_members)) == expected["seqlets"]

    assert len(matrix_rows) == (
        expected["patterns"] * 30 * 4
    )

    for path, digest in protected.items():

        assert sha256(path) == digest, path

    print("Original input and HDF5 unchanged: PASS")

    print("Anchored CWM extraction: PASS")

    return (
        pattern_data,
        matrix_rows,
        pattern_rows,
        feature_rows,
        candidate_count_rows
    )


# ============================================================
# 5. Compare all 16 x 11 cross-species pattern pairs
# ============================================================

def compare_patterns(ecoli, bsub):

    results = []

    for region, coordinates in REGIONS.items():

        selected = np.flatnonzero(
            np.isin(CORE_COORDINATES, coordinates)
        )

        for eco_name, eco in ecoli.items():

            for bsu_name, bsu in bsub.items():

                a = eco["cwm"][selected]

                b = bsu["cwm"][selected]

                min_cov_a = float(
                    eco["coverage"][selected].min()
                )

                min_cov_b = float(
                    bsu["coverage"][selected].min()
                )

                eligible = (
                    min_cov_a >= MIN_COVERAGE
                    and min_cov_b >= MIN_COVERAGE
                    and np.isfinite(a).all()
                    and np.isfinite(b).all()
                )

                row = {
                    "region": region,
                    "ecoli_pattern": eco_name,
                    "bsub_pattern": bsu_name,
                    "ecoli_n_seqlets": eco["n_seqlets"],
                    "bsub_n_seqlets": bsu["n_seqlets"],
                    "n_positions": len(selected),
                    "ecoli_min_coverage_pct":
                        100 * min_cov_a,
                    "bsub_min_coverage_pct":
                        100 * min_cov_b,
                    "coverage_qc": eligible,
                    "cwm_cosine": np.nan,
                    "cwm_pearson": np.nan,
                    "ppm_similarity": np.nan,
                    "ecoli_region_contribution_fraction":
                        np.nan,
                    "bsub_region_contribution_fraction":
                        np.nan,
                    "shared_top_positive_features": ""
                }

                if eligible:

                    row["cwm_cosine"] = (
                        cosine_similarity(a, b)
                    )

                    row["cwm_pearson"] = (
                        pearson_similarity(a, b)
                    )

                    row["ppm_similarity"] = (
                        ppm_similarity(
                            eco["ppm"][selected],
                            bsu["ppm"][selected]
                        )
                    )

                    # Contribution mass in this region,
                    # relative to the complete 30-bp window.

                    for prefix, item, submatrix in [
                        ("ecoli", eco, a),
                        ("bsub", bsu, b)
                    ]:

                        full = item["cwm"]

                        if (
                            np.isfinite(full).all()
                            and item["coverage"].min()
                                >= MIN_COVERAGE
                        ):

                            denominator = np.abs(full).sum()

                            if denominator > 0:

                                row[
                                    f"{prefix}_region_"
                                    "contribution_fraction"
                                ] = (
                                    np.abs(submatrix).sum()
                                    / denominator
                                )

                    row[
                        "shared_top_positive_features"
                    ] = shared_positive_features(
                        a, b, coordinates
                    )

                results.append(row)

    df = pd.DataFrame(results)

    assert len(df) == 16 * 11 * 3

    assert not df.duplicated([
        "region",
        "ecoli_pattern",
        "bsub_pattern"
    ]).any()

    # Rank each species' patterns by CWM cosine.
    # Mutual best = each is the other's top-scoring match.
    # Ties receive the same rank.

    df["ecoli_to_bsub_rank"] = (
        df.groupby(
            ["region", "ecoli_pattern"]
        )["cwm_cosine"]
        .rank(
            ascending=False,
            method="min"
        )
    )

    df["bsub_to_ecoli_rank"] = (
        df.groupby(
            ["region", "bsub_pattern"]
        )["cwm_cosine"]
        .rank(
            ascending=False,
            method="min"
        )
    )

    df["mutual_best"] = (
        df["ecoli_to_bsub_rank"].eq(1)
        & df["bsub_to_ecoli_rank"].eq(1)
    )

    return df.sort_values(
        ["region", "cwm_cosine"],
        ascending=[True, False]
    )


# ============================================================
# 6. Main
# ============================================================

def main():

    FIG5_OUT.mkdir(exist_ok=True)

    all_data = {}

    all_matrices = []

    all_patterns = []

    all_features = []

    all_candidate_counts = []

    for species in ["ecoli", "bsub"]:

        data, matrices, patterns, features, counts = (
            analyze_species(species)
        )

        all_data[species] = data

        all_matrices.extend(matrices)

        all_patterns.extend(patterns)

        all_features.extend(features)

        all_candidate_counts.extend(counts)

    assert len(all_patterns) == 27

    assert len(all_matrices) == 27 * 30 * 4

    assert len(all_features) == 27 * 5

    assert len(all_candidate_counts) == 27 * 5

    save_table(
        all_matrices,
        OUT / "pause_anchored_CWM_PPM.tsv.gz"
    )

    save_table(
        all_patterns,
        OUT / "pause_only_anchored_pattern_summary.tsv"
    )

    comparison = compare_patterns(
        all_data["ecoli"],
        all_data["bsub"]
    )

    save_table(
        comparison,
        OUT / "cross_species_pattern_similarity.tsv"
    )

    full_core = comparison.loc[
        comparison["region"].eq("full_core")
    ]

    assert len(full_core) == 176

    save_table(
        full_core,
        OUT / "cross_species_full_core_similarity.tsv"
    )

    mutual_best = comparison.loc[
        comparison["mutual_best"]
    ]

    save_table(
        mutual_best,
        OUT / "cross_species_mutual_best_matches.tsv"
    )

    # Figure 5 results are stored separately.

    save_table(
        all_features,
        FIG5_OUT / "candidate_feature_matches.tsv"
    )

    save_table(
        all_candidate_counts,
        FIG5_OUT / "candidate_match_count_distribution.tsv"
    )

    parameters = {
        "analysis": "pause_only_pattern_comparison",
        "orientation": "transcription_forward_only",
        "coordinate_alignment":
            "original_seqlet_pause_coordinates",
        "comparison_regions": {
            name: values.tolist()
            for name, values in REGIONS.items()
        },
        "minimum_position_coverage": MIN_COVERAGE,
        "primary_metric": "signed_CWM_cosine",
        "secondary_metrics": [
            "CWM_Pearson",
            "PPM_one_minus_mean_total_variation"
        ],
        "candidate_feature_core_fraction": 0.90,
        "candidate_features_for_figure5": CANDIDATE
    }

    (OUT / "pattern_comparison_parameters.json").write_text(
        json.dumps(parameters, indent=2) + "\n"
    )

    print("\n===== FINAL COMPARISON SUMMARY =====")

    for region in REGIONS:

        sub = comparison.loc[
            comparison["region"].eq(region)
        ]

        print(
            region,
            "pairs =", len(sub),
            "coverage_pass =",
            int(sub["coverage_qc"].sum()),
            "finite_cosine =",
            int(sub["cwm_cosine"].notna().sum()),
            "mutual_best =",
            int(sub["mutual_best"].sum())
        )

    print("\nPatterns analyzed: 27")

    print("Cross-species pattern pairs: 176")

    print("Regional similarity comparisons: 528")

    print("Figure 5 candidate results stored separately.")

    print("No model retraining.")

    print("No attribution recalculation.")

    print("No TF-MoDISco reclustering.")

    print("No manuscript figures generated.")

    print("PAUSE-ONLY PATTERN COMPARISON PASS")


if __name__ == "__main__":

    main()
