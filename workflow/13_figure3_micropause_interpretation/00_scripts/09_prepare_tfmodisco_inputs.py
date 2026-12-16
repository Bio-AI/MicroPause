#!/usr/bin/env python
# Required Conda environment: ai
#SBATCH --job-name=mp_mod_input
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=workflow/13_figure3_micropause_interpretation/05_tfmodisco_inputs/00_logs/09_prepare_tfmodisco_inputs_%j.log
#SBATCH --open-mode=truncate

import os
import sys

sys.dont_write_bytecode = True

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

WORK = ROOT / "13_figure3_micropause_interpretation"

F2 = ROOT / "12_figure2_micropause_prediction"

SHAP_ROOT = WORK / "02_deepshap_results"

HYP_ROOT = WORK / "04_hypothetical_results"

OUT = WORK / "05_tfmodisco_inputs"

CORE = F2 / "00_scripts/02_train_micropause.py"

HELPER = WORK / "00_scripts/01_test_deepshap.py"

SPECIES = ["ecoli", "bsub"]

SEEDS = [1, 2, 3]

TEST_COUNTS = {
    "ecoli": 28588,
    "bsub": 8268
}

LENGTH = 101

BASES = np.asarray(["A", "C", "G", "T"])

COORDINATES = np.r_[
    np.arange(-51, 0),
    np.arange(1, 51)
]

POSITION_TOL = 1e-4

ADDITIVITY_TOL = 1e-3

LOGIT_TOL = 1e-4

# Post-calculation review criteria.
# These record the previously reviewed discrepancy distribution.
# They are not independent biological significance thresholds.

REVIEW_MAX_ERROR = 1e-3

REVIEW_P999 = 1e-6

REVIEW_MAX_PERCENT = 0.01

REVIEW_RELATIVE_L1 = 1e-6

REVIEW_MIN_PEARSON = 0.999999

IDENTITY_KEYS = [
    "pair_id",
    "label",
    "sequence_101bp",
    "coordinates",
    "bases"
]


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


def read_qc(path):

    df = pd.read_csv(path, sep="\t")

    assert len(df) == 1, path

    return df.iloc[0]


def max_error(a, b):

    return float(np.max(np.abs(a - b)))


def nucleotide_profile(position, onehot):

    counts = onehot.sum(
        axis=0,
        dtype=np.float64
    )

    totals = np.einsum(
        "nbl,nl->bl",
        onehot,
        position,
        dtype=np.float64
    )

    return np.divide(
        totals,
        counts,
        out=np.full((4, LENGTH), np.nan),
        where=counts > 0
    )


def save_table(df, path):

    tmp = path.with_name("." + path.name + ".tmp")

    df.to_csv(tmp, sep="\t", index=False)

    tmp.replace(path)


# ============================================================
# 3. Check original Figure 3A and 3B source statistics
# ============================================================

def verify_shap_profiles(shap_dir, position, onehot):

    importance = pd.read_csv(
        shap_dir / "position_importance.tsv",
        sep="\t"
    )

    importance = (
        importance.loc[importance["group"].eq("all")]
        .set_index("position")
        .loc[COORDINATES]
    )

    np.testing.assert_allclose(
        importance["mean_abs_contribution"].to_numpy(),
        np.abs(position).mean(axis=0),
        atol=1e-9,
        rtol=0
    )

    np.testing.assert_allclose(
        importance["mean_signed_contribution"].to_numpy(),
        position.mean(axis=0),
        atol=1e-9,
        rtol=0
    )

    nucleotide = pd.read_csv(
        shap_dir / "nucleotide_contribution.tsv",
        sep="\t"
    )

    index = pd.MultiIndex.from_product(
        [BASES, COORDINATES],
        names=["nucleotide", "position"]
    )

    nucleotide = (
        nucleotide.loc[nucleotide["group"].eq("all")]
        .set_index(["nucleotide", "position"])
        .loc[index]
    )

    np.testing.assert_allclose(
        nucleotide["mean_signed_contribution"]
        .to_numpy().reshape(4, LENGTH),
        nucleotide_profile(position, onehot),
        atol=1e-9,
        rtol=0,
        equal_nan=True
    )


# ============================================================
# 4. Prepare one species
# ============================================================

def prepare_species(species):

    start = time.perf_counter()

    n = TEST_COUNTS[species]

    print(f"\n===== {species} =====", flush=True)

    reference = None

    hypothetical_by_seed = []

    shap_position_by_seed = []

    hyp_position_by_seed = []

    logits_by_seed = []

    baselines = []

    review_rows = []

    for seed in SEEDS:

        print(f"\n----- Seed {seed} -----", flush=True)

        hyp_dir = HYP_ROOT / f"{species}_seed{seed}"

        shap_dir = SHAP_ROOT / f"{species}_seed{seed}"

        hyp_path = hyp_dir / "hypothetical_contributions.npz"

        shap_path = shap_dir / "raw_shap_attributions.npz"

        hqc = read_qc(
            hyp_dir / "hypothetical_qc_summary.tsv"
        )

        sqc = read_qc(
            shap_dir / "deepshap_qc_summary.tsv"
        )

        assert hqc["species"] == sqc["species"] == species
        assert hqc["seed"] == sqc["seed"] == seed

        assert hqc["status"] in ["PASS", "REVIEW"]
        assert sqc["status"] == "PASS"

        assert hqc["test_sequences"] == n
        assert sqc["test_sequences"] == n

        assert hqc["background_n"] == 200
        assert sqc["background_n"] == 200
        assert sqc["background_group"] == "BG200"

        assert hqc["length_bp"] == LENGTH

        # ----------------------------------------------------
        # 4.1 Verify provenance and file integrity
        # ----------------------------------------------------

        dataset = (
            F2 / "01_cleaned_datasets"
            / f"{species}_matched_201bp_cleaned.tsv.gz"
        )

        checkpoint = (
            F2 / "02_training_results"
            / f"{species}_L101_seed{seed}"
            / "best_model.pt"
        )

        manifest = (
            WORK / "01_deepshap_qc"
            / f"{species}_pilot_inputs.tsv.gz"
        )

        assert hqc["dataset_sha256"] == sqc["dataset_sha256"]

        assert hqc["checkpoint_sha256"] == sqc[
            "checkpoint_sha256"
        ]

        assert hqc["core_sha256"] == sqc["core_sha256"]

        assert hqc["original_shap_sha256"] == sqc[
            "raw_attribution_sha256"
        ]

        hashes = {
            dataset: hqc["dataset_sha256"],
            checkpoint: hqc["checkpoint_sha256"],
            manifest: hqc["background_manifest_sha256"],
            CORE: hqc["core_sha256"],
            HELPER: hqc["helper_script_sha256"],
            hyp_path: hqc["output_sha256"],
            shap_path: hqc["original_shap_sha256"]
        }

        for path, expected in hashes.items():

            assert sha256(path) == expected, path

        print("Input SHA256 verification: PASS")

        # ----------------------------------------------------
        # 4.2 Read matrices and check sequence identities
        # ----------------------------------------------------

        with np.load(hyp_path, allow_pickle=False) as h, \
             np.load(shap_path, allow_pickle=False) as s:

            identities = {
                key: h[key]
                for key in IDENTITY_KEYS
            }

            for key in IDENTITY_KEYS:

                np.testing.assert_array_equal(
                    identities[key],
                    s[key]
                )

            onehot = h["onehot"]

            hypothetical = h["hypothetical_contribs"]

            logits = h["logits"]

            baseline = float(h["baseline_logit"].item())

            raw_shap = s["shap_values"]

            original_logits = s["logits"]

            original_baseline = float(
                s["baseline_logit"].item()
            )

        expected_shape = (n, 4, LENGTH)

        assert onehot.shape == expected_shape
        assert hypothetical.shape == expected_shape
        assert raw_shap.shape == expected_shape

        assert hypothetical.dtype == np.float32

        assert np.isfinite(hypothetical).all()
        assert np.isfinite(raw_shap).all()
        assert np.isfinite(logits).all()

        assert logits.shape == (n,)

        assert np.isin(onehot, [0, 1]).all()
        assert (onehot.sum(axis=1) == 1).all()

        np.testing.assert_array_equal(
            identities["bases"], BASES
        )

        np.testing.assert_array_equal(
            identities["coordinates"], COORDINATES
        )

        # Decode one-hot matrices independently.

        decoded = np.asarray([
            "".join(row)
            for row in BASES[onehot.argmax(axis=1)]
        ])

        np.testing.assert_array_equal(
            decoded,
            identities["sequence_101bp"]
        )

        if reference is None:

            reference = {
                **identities,
                "onehot": onehot
            }

            labels = reference["label"]

            assert int((labels == 0).sum()) == n // 2

            assert int((labels == 1).sum()) == n // 2

            metadata = pd.DataFrame({
                "pair_id": reference["pair_id"],
                "label": labels
            })

            assert not metadata.duplicated(
                ["pair_id", "label"]
            ).any()

            pair_qc = metadata.groupby("pair_id")[
                "label"
            ].agg(["size", "sum"])

            assert pair_qc["size"].eq(2).all()
            assert pair_qc["sum"].eq(1).all()

        else:

            for key in IDENTITY_KEYS:

                np.testing.assert_array_equal(
                    identities[key],
                    reference[key]
                )

            np.testing.assert_array_equal(
                onehot,
                reference["onehot"]
            )

        print("Sequence identity and orientation metadata: PASS")

        # ----------------------------------------------------
        # 4.3 Recalculate attribution consistency
        # ----------------------------------------------------

        assert max_error(
            logits, original_logits
        ) <= LOGIT_TOL

        assert abs(
            baseline - original_baseline
        ) <= 1e-5

        assert abs(
            baseline - hqc["baseline_logit"]
        ) <= 1e-5

        shap_position = raw_shap.sum(
            axis=1,
            dtype=np.float64
        )

        del raw_shap

        hyp_position = (
            hypothetical * onehot
        ).sum(
            axis=1,
            dtype=np.float64
        )

        additivity_error = max_error(
            baseline + hyp_position.sum(axis=1),
            logits
        )

        assert additivity_error <= ADDITIVITY_TOL

        diff = np.abs(
            shap_position - hyp_position
        )

        maximum = float(diff.max())

        mean_error = float(diff.mean())

        p999 = float(np.quantile(diff, 0.999))

        n_over = int((diff > POSITION_TOL).sum())

        percent_over = 100 * n_over / diff.size

        relative_l1 = float(
            diff.sum()
            / max(np.abs(shap_position).sum(), 1e-12)
        )

        pearson = float(
            np.corrcoef(
                shap_position.ravel(),
                hyp_position.ravel()
            )[0, 1]
        )

        # Confirm reported QC statistics independently.

        checks = {
            "position_max_abs_difference": maximum,
            "position_mean_abs_difference": mean_error,
            "position_error_P999": p999,
            "positions_over_tolerance_pct": percent_over,
            "position_relative_L1_difference": relative_l1,
            "position_pearson_r": pearson
        }

        for key, value in checks.items():

            np.testing.assert_allclose(
                value,
                hqc[key],
                rtol=1e-6,
                atol=1e-12
            )

        assert n_over == hqc["positions_over_tolerance"]

        # Review acceptance without overwriting original QC.

        assert maximum <= REVIEW_MAX_ERROR
        assert p999 <= REVIEW_P999
        assert percent_over <= REVIEW_MAX_PERCENT
        assert relative_l1 <= REVIEW_RELATIVE_L1
        assert pearson >= REVIEW_MIN_PEARSON

        print("Original QC status:", hqc["status"])

        print("Full-dataset attribution review: ACCEPTED")

        print("Position maximum error:", maximum)

        print("Position P99.9 error:", p999)

        print("Positions over 1e-4 (%):", percent_over)

        # ----------------------------------------------------
        # 4.4 Verify original Figure 3A / 3B statistics
        # ----------------------------------------------------

        verify_shap_profiles(
            shap_dir,
            shap_position,
            onehot
        )

        print("Figure 3A / 3B source statistics: PASS")

        hypothetical_by_seed.append(hypothetical)

        shap_position_by_seed.append(shap_position)

        hyp_position_by_seed.append(hyp_position)

        logits_by_seed.append(logits)

        baselines.append(baseline)

        review_rows.append({
            "species": species,
            "seed": seed,
            "original_status": hqc["status"],
            "position_max_abs_difference": maximum,
            "position_error_P999": p999,
            "positions_over_tolerance": n_over,
            "positions_over_tolerance_pct": percent_over,
            "position_relative_L1_difference": relative_l1,
            "position_pearson_r": pearson,
            "additivity_max_error": additivity_error,
            "hypothetical_sha256": hqc["output_sha256"],
            "original_shap_sha256":
                hqc["original_shap_sha256"],
            "review_status": "ACCEPTED_FOR_INPUT"
        })

    # --------------------------------------------------------
    # 4.5 Average three hypothetical contribution matrices
    # --------------------------------------------------------

    mean_hypothetical = np.mean(
        np.stack(hypothetical_by_seed),
        axis=0,
        dtype=np.float64
    ).astype(np.float32)

    mean_logits = np.mean(
        np.stack(logits_by_seed),
        axis=0,
        dtype=np.float64
    )

    mean_baseline = float(np.mean(baselines))

    assert mean_hypothetical.shape == (n, 4, LENGTH)

    assert np.isfinite(mean_hypothetical).all()

    mean_observed_position = (
        mean_hypothetical * reference["onehot"]
    ).sum(
        axis=1,
        dtype=np.float64
    )

    mean_shap_position = np.mean(
        np.stack(shap_position_by_seed),
        axis=0,
        dtype=np.float64
    )

    expected_mean_observed = np.mean(
        np.stack(hyp_position_by_seed),
        axis=0,
        dtype=np.float64
    )

    averaging_error = max_error(
        mean_observed_position,
        expected_mean_observed
    )

    assert averaging_error <= 1e-5

    mean_additivity_error = max_error(
        mean_baseline
        + mean_observed_position.sum(axis=1),
        mean_logits
    )

    assert mean_additivity_error <= ADDITIVITY_TOL

    mean_position_error = max_error(
        mean_observed_position,
        mean_shap_position
    )

    assert mean_position_error <= REVIEW_MAX_ERROR

    # --------------------------------------------------------
    # 4.6 Verify aggregate Figure 3A / 3B consistency
    # --------------------------------------------------------

    # Figure 3A:
    # First absolute contribution, then average across seeds.

    figure3a_shap = np.mean([
        np.abs(p).mean(axis=0)
        for p in shap_position_by_seed
    ], axis=0)

    figure3a_hyp = np.mean([
        np.abs(p).mean(axis=0)
        for p in hyp_position_by_seed
    ], axis=0)

    figure3a_error = max_error(
        figure3a_shap,
        figure3a_hyp
    )

    # Figure 3B:
    # Conditional mean contribution by observed nucleotide.

    figure3b_shap = nucleotide_profile(
        mean_shap_position,
        reference["onehot"]
    )

    figure3b_hyp = nucleotide_profile(
        mean_observed_position,
        reference["onehot"]
    )

    figure3b_error = float(
        np.nanmax(
            np.abs(figure3b_shap - figure3b_hyp)
        )
    )

    assert figure3a_error <= POSITION_TOL
    assert figure3b_error <= POSITION_TOL

    # --------------------------------------------------------
    # 4.7 Save TF-MoDISco input
    # --------------------------------------------------------

    output = OUT / f"{species}_tfmodisco_inputs.npz"

    temp = OUT / f".{species}_tfmodisco_inputs.tmp.npz"

    np.savez_compressed(
        temp,

        pair_id=reference["pair_id"],

        label=reference["label"],

        sequence_101bp=reference["sequence_101bp"],

        coordinates=COORDINATES,

        bases=BASES,

        seeds=np.asarray(SEEDS),

        onehot=reference["onehot"],

        mean_hypothetical_contribs=mean_hypothetical,

        mean_logits=mean_logits,

        mean_baseline_logit=np.asarray(mean_baseline)
    )

    # Independently reopen the saved file.

    with np.load(temp, allow_pickle=False) as saved:

        np.testing.assert_array_equal(
            saved["onehot"],
            reference["onehot"]
        )

        np.testing.assert_array_equal(
            saved["mean_hypothetical_contribs"],
            mean_hypothetical
        )

        for key in IDENTITY_KEYS:

            np.testing.assert_array_equal(
                saved[key],
                reference[key]
            )

        np.testing.assert_array_equal(
            saved["seeds"],
            np.asarray(SEEDS)
        )

    temp.replace(output)

    summary = {
        "species": species,
        "test_sequences": n,
        "pause_sequences": n // 2,
        "nonpause_sequences": n // 2,
        "n_model_seeds": len(SEEDS),
        "background_n_per_model": 200,
        "length_bp": LENGTH,
        "matrix_shape": str(mean_hypothetical.shape),
        "matrix_dtype": str(mean_hypothetical.dtype),
        "mean_baseline_logit": mean_baseline,
        "hypothetical_min": float(mean_hypothetical.min()),
        "hypothetical_max": float(mean_hypothetical.max()),
        "averaging_max_error": averaging_error,
        "mean_additivity_max_error": mean_additivity_error,
        "mean_position_max_difference": mean_position_error,
        "figure3a_profile_max_difference": figure3a_error,
        "figure3b_profile_max_difference": figure3b_error,
        "runtime_minutes":
            (time.perf_counter() - start) / 60,
        "input_sha256": sha256(output),
        "status": "PASS"
    }

    print("\n===== Final species QC =====")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print("Output:", output)

    return summary, review_rows


# ============================================================
# 5. Main
# ============================================================

def main():

    print("===== TF-MoDISco input preparation =====")

    print("All held-out test sequences will be retained.")

    print("Seed aggregation: arithmetic mean.")

    print("Original REVIEW statuses will be preserved.")

    print("Post-calculation review criteria:")

    print("Maximum position error:", REVIEW_MAX_ERROR)
    print("P99.9 position error:", REVIEW_P999)
    print("Maximum percentage over 1e-4:", REVIEW_MAX_PERCENT)
    print("Relative L1:", REVIEW_RELATIVE_L1)
    print("Minimum Pearson:", REVIEW_MIN_PEARSON)

    summaries = []

    reviews = []

    for species in SPECIES:

        summary, rows = prepare_species(species)

        summaries.append(summary)

        reviews.extend(rows)

    summary_df = pd.DataFrame(summaries)

    review_df = pd.DataFrame(reviews)

    assert len(summary_df) == 2

    assert len(review_df) == 6

    assert summary_df["status"].eq("PASS").all()

    assert review_df["review_status"].eq(
        "ACCEPTED_FOR_INPUT"
    ).all()

    save_table(
        summary_df,
        OUT / "tfmodisco_input_qc.tsv"
    )

    save_table(
        review_df,
        OUT / "source_attribution_review.tsv"
    )

    print("\n===== FINAL INPUT PREPARATION QC =====")

    print("Species: 2")
    print("Source models: 6")
    print("Total unique dataset rows: 36856")
    print("No test sequence subsampling.")
    print("No model retraining.")
    print("No attribution recalculation.")
    print("No TF-MoDISco clustering performed.")

    print("TF-MoDISco INPUT PREPARATION PASS")


if __name__ == "__main__":

    main()
