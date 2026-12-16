#!/usr/bin/env python
# Required Conda environment: ai
#SBATCH --job-name=mp_shap_summary
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=workflow/13_figure3_micropause_interpretation/02_deepshap_results/00_logs/04_summarize_deepshap_%j.log
#SBATCH --open-mode=truncate

import hashlib
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from scipy.stats import spearmanr, pearsonr


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

WORK = ROOT / "13_figure3_micropause_interpretation"

F2 = ROOT / "12_figure2_micropause_prediction"

RESULTS = WORK / "02_deepshap_results"

OUT = RESULTS / "01_summary"

SPECIES = ["ecoli", "bsub"]

SEEDS = [1, 2, 3]

BASES = ["A", "C", "G", "T"]

COORDINATES = np.r_[
    np.arange(-51, 0),
    np.arange(1, 51)
]

EXPECTED_COUNTS = {
    "ecoli": 28588,
    "bsub": 8268
}

ADDITIVITY_TOL = 1e-3


# ============================================================
# 2. Helper functions
# ============================================================

def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def correlation(a, b):

    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()

    assert a.shape == b.shape

    valid = np.isfinite(a) & np.isfinite(b)

    a = a[valid]
    b = b[valid]

    assert len(a) >= 3

    return {
        "n_values": len(a),
        "pearson_r": float(
            pearsonr(a, b).statistic
        ),
        "spearman_rho": float(
            spearmanr(a, b).statistic
        )
    }


def verify_table(recomputed, original, keys):

    columns = list(recomputed.columns)

    a = (
        recomputed[columns]
        .sort_values(keys)
        .reset_index(drop=True)
    )

    b = (
        original[columns]
        .sort_values(keys)
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        a,
        b,
        check_dtype=False,
        check_exact=False,
        rtol=1e-9,
        atol=1e-9
    )


# ============================================================
# 3. Load original held-out test sequences
# ============================================================

def load_test(species):

    path = (
        F2 / "01_cleaned_datasets"
        / f"{species}_matched_201bp_cleaned.tsv.gz"
    )

    df = pd.read_csv(
        path,
        sep="\t",
        dtype={"pair_id": str}
    )

    test = (
        df.loc[df["split"].eq("test")]
        .sort_values(["pair_id", "label"])
        .reset_index(drop=True)
    )

    assert len(test) == EXPECTED_COUNTS[species]

    assert not test.duplicated(
        ["pair_id", "label"]
    ).any()

    assert test["label"].value_counts().to_dict() == {
        0: len(test) // 2,
        1: len(test) // 2
    }

    test["sequence_101bp"] = (
        test["sequence_201bp"].str.slice(50, 151)
    )

    assert test["sequence_101bp"].str.fullmatch(
        r"[ACGT]{101}"
    ).all()

    return test, sha256(path)


# ============================================================
# 4. Replay position and nucleotide summaries
# ============================================================

def summarize_raw(scores, sequences, labels):

    encoded = np.asarray(
        [list(s) for s in sequences],
        dtype="U1"
    )

    groups = {
        "all": np.ones(len(labels), dtype=bool),
        "pause": labels == 1,
        "nonpause": labels == 0
    }

    position_rows = []
    nucleotide_rows = []

    for group, mask in groups.items():

        for j, coordinate in enumerate(COORDINATES):

            values = scores[mask, j]

            position_rows.append({
                "group": group,
                "position": int(coordinate),
                "n_sequences": int(mask.sum()),
                "mean_abs_contribution":
                    float(np.abs(values).mean()),
                "mean_signed_contribution":
                    float(values.mean())
            })

            for base in BASES:

                selected = (
                    mask
                    & (encoded[:, j] == base)
                )

                n = int(selected.sum())

                nucleotide_rows.append({
                    "group": group,
                    "position": int(coordinate),
                    "nucleotide": base,
                    "n_observed": n,
                    "mean_signed_contribution":
                        float(scores[selected, j].mean())
                        if n > 0 else np.nan
                })

    return (
        pd.DataFrame(position_rows),
        pd.DataFrame(nucleotide_rows)
    )


# ============================================================
# 5. Verify each formal DeepSHAP result
# ============================================================

def load_seed(species, seed, test, dataset_hash):

    directory = RESULTS / f"{species}_seed{seed}"

    qc = pd.read_csv(
        directory / "deepshap_qc_summary.tsv",
        sep="\t"
    )

    assert len(qc) == 1

    qc = qc.iloc[0]

    assert qc["status"] == "PASS"
    assert qc["species"] == species
    assert qc["seed"] == seed
    assert qc["length_bp"] == 101
    assert qc["background_n"] == 200
    assert qc["background_group"] == "BG200"
    assert qc["dataset_sha256"] == dataset_hash

    raw_path = directory / "raw_shap_attributions.npz"

    assert (
        sha256(raw_path)
        == qc["raw_attribution_sha256"]
    )

    with np.load(
        raw_path,
        allow_pickle=False
    ) as data:

        raw = data["shap_values"]

        labels = data["label"]

        sequences = data["sequence_101bp"]

        logits = data["logits"]

        baseline = float(data["baseline_logit"])

        assert raw.shape == (
            len(test), 4, 101
        )

        assert np.isfinite(raw).all()

        np.testing.assert_array_equal(
            data["coordinates"],
            COORDINATES
        )

        np.testing.assert_array_equal(
            data["bases"],
            BASES
        )

        np.testing.assert_array_equal(
            data["pair_id"],
            test["pair_id"].to_numpy(dtype=str)
        )

        np.testing.assert_array_equal(
            labels,
            test["label"].to_numpy()
        )

        np.testing.assert_array_equal(
            sequences,
            test["sequence_101bp"].to_numpy(dtype=str)
        )

    scores = raw.sum(
        axis=1,
        dtype=np.float64
    )

    reconstructed = (
        baseline
        + scores.sum(axis=1)
    )

    error = np.abs(logits - reconstructed)

    assert np.isfinite(error).all()

    assert error.max() <= ADDITIVITY_TOL

    # Recompute the summaries from raw attributions.

    positions, nucleotides = summarize_raw(
        scores,
        sequences,
        labels
    )

    original_positions = pd.read_csv(
        directory / "position_importance.tsv",
        sep="\t"
    )

    original_nucleotides = pd.read_csv(
        directory / "nucleotide_contribution.tsv",
        sep="\t"
    )

    verify_table(
        positions,
        original_positions,
        ["group", "position"]
    )

    verify_table(
        nucleotides,
        original_nucleotides,
        ["group", "position", "nucleotide"]
    )

    positions.insert(0, "seed", seed)
    positions.insert(0, "species", species)

    nucleotides.insert(0, "seed", seed)
    nucleotides.insert(0, "species", species)

    print(
        f"{species} seed={seed}: "
        f"shape={raw.shape}; "
        f"max_additivity_error={error.max():.3e}; "
        "sample identity PASS; "
        "summary replay PASS",
        flush=True
    )

    return scores, positions, nucleotides


# ============================================================
# 6. Cross-seed consistency
# ============================================================

def compare_seeds(species, results):

    rows = []

    for s1, s2 in combinations(SEEDS, 2):

        a_scores, a_pos, a_nuc = results[s1]

        b_scores, b_pos, b_nuc = results[s2]

        for group in ["all", "pause", "nonpause"]:

            a = (
                a_pos.loc[a_pos["group"].eq(group)]
                .sort_values("position")
                ["mean_abs_contribution"]
                .to_numpy()
            )

            b = (
                b_pos.loc[b_pos["group"].eq(group)]
                .sort_values("position")
                ["mean_abs_contribution"]
                .to_numpy()
            )

            rows.append({
                "species": species,
                "seed_1": s1,
                "seed_2": s2,
                "group": group,
                "metric": "positional_importance",
                **correlation(a, b)
            })

            a = (
                a_nuc.loc[a_nuc["group"].eq(group)]
                .sort_values(["position", "nucleotide"])
                ["mean_signed_contribution"]
                .to_numpy()
            )

            b = (
                b_nuc.loc[b_nuc["group"].eq(group)]
                .sort_values(["position", "nucleotide"])
                ["mean_signed_contribution"]
                .to_numpy()
            )

            rows.append({
                "species": species,
                "seed_1": s1,
                "seed_2": s2,
                "group": group,
                "metric": "nucleotide_contribution",
                **correlation(a, b)
            })

        # Compare individual sequence-position scores.
        # This is stricter than comparing average profiles.

        rows.append({
            "species": species,
            "seed_1": s1,
            "seed_2": s2,
            "group": "all",
            "metric": "individual_position_scores",
            **correlation(a_scores, b_scores)
        })

    return pd.DataFrame(rows)


# ============================================================
# 7. Contribution fraction in the core region
# ============================================================

def core_fraction(positions):

    rows = []

    for (species, seed, group), part in positions.groupby(
        ["species", "seed", "group"]
    ):

        values = part["mean_abs_contribution"]

        core = part["position"].between(-15, 15)

        assert core.sum() == 30
        assert values.sum() > 0

        percentage = (
            values.loc[core].sum()
            / values.sum()
            * 100
        )

        rows.append({
            "species": species,
            "seed": seed,
            "group": group,
            "core_positions": 30,
            "total_positions": 101,
            "core_contribution_pct": percentage
        })

    return pd.DataFrame(rows)


# ============================================================
# 8. Main analysis
# ============================================================

def main():

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    all_positions = []
    all_nucleotides = []
    all_correlations = []

    print("===== Final DeepSHAP aggregation =====")

    for species in SPECIES:

        test, dataset_hash = load_test(species)

        results = {}

        for seed in SEEDS:

            result = load_seed(
                species,
                seed,
                test,
                dataset_hash
            )

            results[seed] = result

            all_positions.append(result[1])
            all_nucleotides.append(result[2])

        consistency = compare_seeds(
            species,
            results
        )

        all_correlations.append(consistency)

        del results

    positions = pd.concat(
        all_positions,
        ignore_index=True
    )

    nucleotides = pd.concat(
        all_nucleotides,
        ignore_index=True
    )

    consistency = pd.concat(
        all_correlations,
        ignore_index=True
    )

    assert len(positions) == 6 * 3 * 101

    assert len(nucleotides) == 6 * 3 * 404

    # Identical samples must give identical counts.

    assert positions.groupby(
        ["species", "group", "position"]
    )["n_sequences"].nunique().eq(1).all()

    assert nucleotides.groupby(
        ["species", "group", "position", "nucleotide"]
    )["n_observed"].nunique().eq(1).all()

    # --------------------------------------------------------
    # Figure 3A: mean and sample SD across three seeds
    # --------------------------------------------------------

    fig3a = positions.groupby(
        ["species", "group", "position"],
        as_index=False
    ).agg(
        n_seeds=("seed", "nunique"),
        n_sequences=("n_sequences", "first"),
        importance_mean=("mean_abs_contribution", "mean"),
        importance_SD=("mean_abs_contribution", "std"),
        signed_mean=("mean_signed_contribution", "mean"),
        signed_SD=("mean_signed_contribution", "std")
    )

    assert len(fig3a) == 2 * 3 * 101

    assert fig3a["n_seeds"].eq(3).all()

    # --------------------------------------------------------
    # Figure 3B: conditional signed nucleotide contribution
    # --------------------------------------------------------

    fig3b = nucleotides.groupby(
        ["species", "group", "position", "nucleotide"],
        as_index=False
    ).agg(
        n_seeds=("seed", "nunique"),
        n_valid_seeds=("mean_signed_contribution", "count"),
        n_observed=("n_observed", "first"),
        contribution_mean=("mean_signed_contribution", "mean"),
        contribution_SD=("mean_signed_contribution", "std")
    )

    assert len(fig3b) == 2 * 3 * 404

    assert fig3b["n_seeds"].eq(3).all()

    # --------------------------------------------------------
    # Core-region contribution fraction
    # --------------------------------------------------------

    core = core_fraction(positions)

    core_summary = core.groupby(
        ["species", "group"],
        as_index=False
    ).agg(
        n_seeds=("seed", "count"),
        core_pct_mean=("core_contribution_pct", "mean"),
        core_pct_SD=("core_contribution_pct", "std")
    )

    # --------------------------------------------------------
    # Save final tables
    # --------------------------------------------------------

    outputs = {
        "figure3a_position_importance.tsv": fig3a,
        "figure3b_nucleotide_contribution.tsv": fig3b,
        "cross_seed_consistency.tsv": consistency,
        "core_region_contribution.tsv": core,
        "core_region_contribution_summary.tsv": core_summary
    }

    for name, table in outputs.items():

        path = OUT / name

        table.to_csv(
            path,
            sep="\t",
            index=False
        )

        print("Saved:", path)

    # --------------------------------------------------------
    # Print the key results
    # --------------------------------------------------------

    print("\n===== Cross-seed consistency: all samples =====")

    print(
        consistency.loc[
            consistency["group"].eq("all")
        ].round(6).to_string(index=False)
    )

    print("\n===== Core-region contribution =====")

    print(
        core_summary.round(6).to_string(index=False)
    )

    for species in SPECIES:

        print(f"\n===== {species}: Top 15 positions =====")

        part = fig3a.loc[
            fig3a["species"].eq(species)
            & fig3a["group"].eq("all")
        ]

        print(
            part.sort_values(
                "importance_mean",
                ascending=False
            ).head(15).round(6).to_string(index=False)
        )

    print("\n===== Final QC =====")

    print("Models: 6")
    print("Raw attribution integrity: PASS")
    print("Identical test sample membership: PASS")
    print("Position summary replay: PASS")
    print("Nucleotide summary replay: PASS")
    print("Cross-seed comparisons: COMPLETED")
    print("Figure 3A data rows:", len(fig3a))
    print("Figure 3B data rows:", len(fig3b))
    print("No attribution recalculation performed.")
    print("No model retraining performed.")
    print("No TF-MoDISco analysis performed.")
    print("DEEPSHAP FINAL SUMMARY PASS")


if __name__ == "__main__":

    main()
