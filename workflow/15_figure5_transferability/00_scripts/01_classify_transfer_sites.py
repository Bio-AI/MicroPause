#!/usr/bin/env python3
"""Classify cross-species prediction outcomes using source-validation
maximum-F1 thresholds and majority voting across three training seeds.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

ROOT = Path(__file__).resolve().parents[2]

FIG2 = ROOT / "12_figure2_micropause_prediction"
FIG4 = ROOT / "14_figure4_cross_species_prediction"
FIG5 = ROOT / "15_figure5_transferability"

OUT = FIG5 / "01_site_classification"

SPECIES = ("ecoli", "bsub")
SEEDS = (1, 2, 3)

EXPECTED_VAL = {
    "ecoli": 29878,
    "bsub": 9974,
}

EXPECTED_TEST = {
    "ecoli": 28588,
    "bsub": 8268,
}

KEYS = ["pair_id", "label"]
GROUPS = ["I", "II", "III", "IV"]

GROUP_NAMES = {
    "I": "Both correct",
    "II": "Within-only correct",
    "III": "Cross-only correct",
    "IV": "Both incorrect",
}

OUTCOME_NAMES = {
    1: {
        "I": "TP/TP",
        "II": "TP/FN",
        "III": "FN/TP",
        "IV": "FN/FN",
    },
    0: {
        "I": "TN/TN",
        "II": "TN/FP",
        "III": "FP/TN",
        "IV": "FP/FP",
    },
}


def read_table(path):
    return pd.read_csv(
        path,
        sep="\t",
        dtype={"pair_id": str},
        low_memory=False,
    )


def sample_keys(df):

    assert not df.duplicated(KEYS).any()
    assert df["pair_id"].notna().all()
    assert df["label"].isin([0, 1]).all()

    return set(
        df[KEYS].itertuples(
            index=False,
            name=None,
        )
    )


def check_scores(df):

    assert df["label"].isin([0, 1]).all()

    assert np.isfinite(
        df["pause_probability"]
    ).all()

    assert df["pause_probability"].between(
        0, 1
    ).all()


# ============================================================
# 1. Load original validation and test sample identities
# ============================================================

datasets = {}

for species in SPECIES:

    df = read_table(
        FIG2 / "01_cleaned_datasets"
        / f"{species}_matched_201bp_cleaned.tsv.gz"
    )

    datasets[species] = {}

    for split, expected in [
        ("val", EXPECTED_VAL[species]),
        ("test", EXPECTED_TEST[species]),
    ]:

        sub = df.loc[
            df["split"].eq(split),
            KEYS,
        ].copy()

        assert len(sub) == expected
        assert sub["label"].isin([0, 1]).all()

        qc = sub.groupby("pair_id")["label"].agg(
            ["size", "sum"]
        )

        assert (
            qc["size"].eq(2)
            & qc["sum"].eq(1)
        ).all()

        datasets[species][split] = (
            sub.reset_index(drop=True)
        )

    print(
        f"{species}: "
        f"Validation={EXPECTED_VAL[species]}, "
        f"Test={EXPECTED_TEST[species]}"
    )


# ============================================================
# 2. Determine six thresholds from SOURCE validation only
# ============================================================

thresholds = {}
threshold_rows = []

print("\n===== SOURCE VALIDATION THRESHOLDS =====")

for source in SPECIES:
    for seed in SEEDS:

        folder = (
            FIG2 / "02_training_results"
            / f"{source}_L101_seed{seed}"
        )

        val = read_table(
            folder / "best_validation_predictions.tsv.gz"
        )

        check_scores(val)

        assert len(val) == EXPECTED_VAL[source]

        assert sample_keys(val) == sample_keys(
            datasets[source]["val"]
        )

        y = val["label"].to_numpy()
        p = val["pause_probability"].to_numpy()

        precision, recall, candidates = (
            precision_recall_curve(y, p)
        )

        # The final PR point has no corresponding threshold.
        precision = precision[:-1]
        recall = recall[:-1]

        denominator = precision + recall

        f1 = np.divide(
            2 * precision * recall,
            denominator,
            out=np.zeros_like(denominator),
            where=denominator > 0,
        )

        # Choose the highest threshold if maximum F1 is tied.
        best = np.flatnonzero(
            f1 == f1.max()
        )[-1]

        threshold = float(candidates[best])

        thresholds[(source, seed)] = threshold

        predicted = p >= threshold

        tp = int(((y == 1) & predicted).sum())
        fp = int(((y == 0) & predicted).sum())
        fn = int(((y == 1) & ~predicted).sum())
        tn = int(((y == 0) & ~predicted).sum())

        threshold_rows.append({
            "source_species": source,
            "seed": seed,
            "length_bp": 101,
            "validation_rows": len(val),
            "threshold": threshold,
            "validation_F1": float(f1[best]),
            "validation_precision": float(precision[best]),
            "validation_recall": float(recall[best]),
            "validation_FPR": fp / (fp + tn),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
        })

        print(
            f"{source:6s} seed={seed}: "
            f"threshold={threshold:.6f}; "
            f"F1={f1[best]:.6f}; "
            f"Precision={precision[best]:.6f}; "
            f"Recall={recall[best]:.6f}"
        )

assert len(thresholds) == 6

print("\nSOURCE VALIDATION THRESHOLDS: PASS")


# ============================================================
# 3. Read existing held-out test predictions
# ============================================================

within = read_table(
    FIG2 / "04_figure2b_test_evaluation"
    / "figure2b_test_predictions.tsv.gz"
)

within = within.loc[
    within["length_bp"].eq(101)
    & within["model"].eq("MicroPause")
].copy()

within["source_species"] = within["species"]
within["target_species"] = within["species"]

cross = read_table(
    FIG4 / "01_test_evaluation"
    / "figure4_cross_species_predictions.tsv.gz"
)

cross = cross.loc[
    cross["length_bp"].eq(101)
].copy()

columns = [
    "source_species",
    "target_species",
    "seed",
    "pair_id",
    "label",
    "pause_probability",
]

pred = pd.concat(
    [
        within[columns],
        cross[columns],
    ],
    ignore_index=True,
)

pred["seed"] = pd.to_numeric(
    pred["seed"]
).astype(int)

check_scores(pred)

assert len(pred) == 221136

assert not pred.duplicated([
    "source_species",
    "target_species",
    "seed",
    "pair_id",
    "label",
]).any()

print("TEST PREDICTION QC: PASS")


# ============================================================
# 4. Majority voting and sixteen-group classification
# ============================================================

all_sites = []
summary_rows = []

for target in SPECIES:

    source_cross = (
        "bsub" if target == "ecoli" else "ecoli"
    )

    sites = datasets[target]["test"].copy()

    expected_keys = sample_keys(sites)

    sites.insert(
        0,
        "target_species",
        target,
    )

    sites["length_bp"] = 101
    sites["within_source"] = target
    sites["cross_source"] = source_cross

    index = pd.MultiIndex.from_frame(
        sites[KEYS]
    )

    # --------------------------------------------------------
    # 4.1 Apply frozen per-seed classification thresholds
    # --------------------------------------------------------

    for role, source in [
        ("within", target),
        ("cross", source_cross),
    ]:

        vote_columns = []

        for seed in SEEDS:

            sub = pred.loc[
                pred["source_species"].eq(source)
                & pred["target_species"].eq(target)
                & pred["seed"].eq(seed)
            ].copy()

            assert len(sub) == EXPECTED_TEST[target]

            assert sample_keys(sub) == expected_keys

            scores = (
                sub.set_index(KEYS)["pause_probability"]
                .reindex(index)
                .to_numpy()
            )

            assert np.isfinite(scores).all()

            prob_col = f"{role}_prob_seed{seed}"
            vote_col = f"{role}_vote_seed{seed}"

            sites[prob_col] = scores

            sites[vote_col] = (
                scores >= thresholds[(source, seed)]
            ).astype("int8")

            vote_columns.append(vote_col)

        # Number of models predicting pause.
        sites[f"{role}_votes"] = (
            sites[vote_columns].sum(axis=1)
        )

        # At least two of three models must predict pause.
        sites[f"{role}_prediction"] = (
            sites[f"{role}_votes"] >= 2
        ).astype("int8")

        # Correctness is evaluated against the true label.
        sites[f"{role}_correct"] = (
            sites[f"{role}_prediction"]
            .eq(sites["label"])
        )

    # --------------------------------------------------------
    # 4.2 Assign mutually exclusive groups to ALL test samples
    # --------------------------------------------------------

    w = sites["within_correct"]
    c = sites["cross_correct"]

    sites["transfer_group"] = np.select(
        [
            w & c,
            w & ~c,
            ~w & c,
            ~w & ~c,
        ],
        GROUPS,
        default="INVALID",
    )

    assert sites["transfer_group"].isin(GROUPS).all()

    sites["class"] = sites["label"].map({
        1: "pause",
        0: "non-pause",
    })

    sites["group_description"] = (
        sites["transfer_group"].map(GROUP_NAMES)
    )

    sites["prediction_outcome"] = [
        OUTCOME_NAMES[int(label)][group]
        for label, group in zip(
            sites["label"],
            sites["transfer_group"],
        )
    ]

    # --------------------------------------------------------
    # 4.3 Summarize positive and negative samples separately
    # --------------------------------------------------------

    for label in (1, 0):

        sub = sites.loc[
            sites["label"].eq(label)
        ]

        total = len(sub)

        assert total == EXPECTED_TEST[target] // 2

        class_name = (
            "pause" if label == 1 else "non-pause"
        )

        counts = (
            sub["transfer_group"]
            .value_counts()
            .reindex(GROUPS, fill_value=0)
        )

        assert int(counts.sum()) == total

        print(
            f"\n===== {target}: "
            f"{class_name.upper()} SITES "
            f"(n={total}) ====="
        )

        for group in GROUPS:

            n = int(counts[group])

            summary_rows.append({
                "target_species": target,
                "label": label,
                "class": class_name,
                "group": group,
                "description": GROUP_NAMES[group],
                "prediction_outcome": (
                    OUTCOME_NAMES[label][group]
                ),
                "n_sites": n,
                "total_class_sites": total,
                "proportion": n / total,
                "percentage": 100 * n / total,
            })

            print(
                f"Group {group}: "
                f"{n:6d} "
                f"({100*n/total:6.2f}%) "
                f"{OUTCOME_NAMES[label][group]:5s} "
                f"{GROUP_NAMES[group]}"
            )

        denominator = int(
            counts["I"] + counts["II"]
        )

        failure_rate = (
            counts["II"] / denominator
            if denominator > 0
            else float("nan")
        )

        print(
            "Conditional transfer error rate: "
            f"{100 * failure_rate:.2f}%"
        )

    # --------------------------------------------------------
    # 4.4 Report TPR, FPR and agreement of existing seeds
    # --------------------------------------------------------

    print(
        f"\n===== {target}: "
        "MAJORITY-VOTE SUMMARY ====="
    )

    positive = sites["label"].eq(1)
    negative = sites["label"].eq(0)

    for role in ("within", "cross"):

        detected = sites[f"{role}_prediction"].eq(1)

        tp = int((positive & detected).sum())
        fn = int((positive & ~detected).sum())
        fp = int((negative & detected).sum())
        tn = int((negative & ~detected).sum())

        tpr = tp / (tp + fn)
        fpr = fp / (fp + tn)

        print(
            f"{role}: "
            f"TP={tp} FN={fn} FP={fp} TN={tn}; "
            f"TPR={tpr:.6f}; FPR={fpr:.6f}"
        )

        for label, name in [
            (1, "pause"),
            (0, "non-pause"),
        ]:

            sub = sites.loc[
                sites["label"].eq(label)
            ]

            unanimous = (
                sub[f"{role}_votes"]
                .isin([0, 3])
                .mean()
            )

            print(
                f"  {name}: "
                f"3/3 agreement={100*unanimous:.2f}%"
            )

    all_sites.append(sites)

    print(
        f"\n{target}: "
        "GROUP CLASSIFICATION QC: PASS"
    )


# ============================================================
# 5. Save three formal result files
# ============================================================

threshold_df = pd.DataFrame(threshold_rows)

site_df = pd.concat(
    all_sites,
    ignore_index=True,
)

summary_df = pd.DataFrame(summary_rows)

assert len(threshold_df) == 6
assert len(site_df) == 36856
assert len(summary_df) == 16

assert int(site_df["label"].sum()) == 18428

assert not site_df.duplicated([
    "target_species",
    "pair_id",
    "label",
]).any()

for (species, label), sub in summary_df.groupby(
    ["target_species", "label"]
):

    assert len(sub) == 4

    assert (
        sub["n_sites"].sum()
        == EXPECTED_TEST[species] // 2
    )

    assert np.isclose(
        sub["proportion"].sum(),
        1.0,
    )

assert summary_df["n_sites"].sum() == 36856

threshold_df.to_csv(
    OUT / "validation_thresholds.tsv",
    sep="\t",
    index=False,
)

site_df.to_csv(
    OUT / "transfer_site_classification.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip",
)

summary_df.to_csv(
    OUT / "transfer_group_summary.tsv",
    sep="\t",
    index=False,
)

print("\n===== FINAL SIXTEEN-GROUP SUMMARY =====")

print(
    summary_df.round(6).to_string(index=False)
)

print("\nThreshold records:", len(threshold_df))
print("Test site records:", len(site_df))
print("Group summary records:", len(summary_df))

print("\nFIGURE 5A SITE CLASSIFICATION: PASS")
print("Output directory:", OUT)
