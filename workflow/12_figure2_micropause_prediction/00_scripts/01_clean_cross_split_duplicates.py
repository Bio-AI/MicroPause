#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

OUT = (
    ROOT
    / "12_figure2_micropause_prediction"
    / "01_cleaned_datasets"
)

SOURCES = {
    "ecoli": (
        ROOT
        / "01_ecoli/13_matched_dataset"
        / "Ecoli_4profile_support_ge2.CNN_dataset.tsv.gz"
    ),
    "bsub": (
        ROOT
        / "02_bsub/13_matched_dataset"
        / "Bsub_3rep_support_ge2.CNN_dataset.tsv.gz"
    ),
}

COMPLEMENT = str.maketrans("ACGT", "TGCA")
LENGTHS = (51, 101, 201)
SPLIT_PRIORITY = ("test", "val", "train")


def canonical_sequence(seq):
    """Treat a sequence and its reverse complement as equivalent."""
    rc = seq.str.translate(COMPLEMENT).str[::-1]

    a = seq.to_numpy()
    b = rc.to_numpy()

    return pd.Series(
        np.where(a <= b, a, b),
        index=seq.index,
    )


def get_keys(df, length):
    """Extract the centered L-bp window from the 201-bp sequence."""
    start = (201 - length) // 2

    seq = df["sequence_201bp"].str.slice(
        start,
        start + length,
    )

    return canonical_sequence(seq)


def cross_split_groups(df, length):
    keys = get_keys(df, length)

    audit = pd.DataFrame({
        "key": keys,
        "split": df["split"],
    })

    return int(
        (
            audit.groupby("key", sort=False)["split"]
            .nunique()
            > 1
        ).sum()
    )


def validate_pairs(df, species):
    required = {
        "pair_id",
        "split",
        "label",
        "sequence_201bp",
    }

    assert required.issubset(df.columns)

    assert df["split"].isin(
        ["train", "val", "test"]
    ).all()

    assert df["label"].isin([0, 1]).all()

    assert df["sequence_201bp"].str.fullmatch(
        "[ACGT]{201}"
    ).all()

    pairs = df.groupby("pair_id").agg(
        rows=("label", "size"),
        splits=("split", "nunique"),
        positive_count=("label", "sum"),
    )

    assert (
        (pairs["rows"] == 2)
        & (pairs["splits"] == 1)
        & (pairs["positive_count"] == 1)
    ).all(), f"{species}: invalid pair structure"

    return len(pairs)


def process_species(species, source):

    print(f"\n========== {species} ==========")

    df = pd.read_csv(
        source,
        sep="\t",
        compression="gzip",
        dtype={
            "pair_id": str,
            "split": str,
            "sequence_201bp": str,
        },
    )

    original_pairs = validate_pairs(df, species)

    print("Original pairs:", original_pairs)
    print("Original rows:", len(df))

    before = {
        L: cross_split_groups(df, L)
        for L in LENGTHS
    }

    # The 51-bp window is the strictest sequence-overlap test.
    df["_key51"] = get_keys(df, 51)

    positive = (
        df.loc[
            df["label"] == 1,
            ["pair_id", "split", "_key51"],
        ]
        .rename(columns={"_key51": "positive_key"})
    )

    negative = (
        df.loc[
            df["label"] == 0,
            ["pair_id", "split", "_key51"],
        ]
        .rename(columns={"_key51": "negative_key"})
    )

    pairs = positive.merge(
        negative,
        on=["pair_id", "split"],
        validate="one_to_one",
    )

    assert len(pairs) == original_pairs

    # A key may occur more than once within a split.
    # This step only removes overlap between different splits.
    retained_keys = {}
    retained_pair_ids = set()
    removed_records = []

    for split in SPLIT_PRIORITY:

        subset = (
            pairs.loc[pairs["split"] == split]
            .sort_values("pair_id")
        )

        current_split_keys = {}

        for row in subset.itertuples(index=False):

            keys = {
                row.positive_key,
                row.negative_key,
            }

            conflicting_splits = sorted({
                retained_keys[key]
                for key in keys
                if key in retained_keys
            })

            if conflicting_splits:

                removed_records.append({
                    "species": species,
                    "pair_id": row.pair_id,
                    "split": split,
                    "conflicting_retained_splits": (
                        ",".join(conflicting_splits)
                    ),
                })

            else:

                retained_pair_ids.add(row.pair_id)

                for key in keys:
                    current_split_keys[key] = split

        retained_keys.update(current_split_keys)

    original = df.drop(columns="_key51")

    cleaned = (
        df.loc[
            df["pair_id"].isin(retained_pair_ids)
        ]
        .drop(columns="_key51")
        .copy()
    )

    cleaned_pairs = validate_pairs(cleaned, species)

    assert len(cleaned) == 2 * cleaned_pairs

    # The original test set must remain unchanged.
    original_test = original.loc[
        original["split"] == "test"
    ].reset_index(drop=True)

    cleaned_test = cleaned.loc[
        cleaned["split"] == "test"
    ].reset_index(drop=True)

    assert original_test.equals(cleaned_test), (
        f"{species}: test set changed"
    )

    counts = (
        cleaned.groupby(["split", "label"])
        .size()
        .unstack(fill_value=0)
    )

    assert (counts[0] == counts[1]).all()

    reports = []

    for length in LENGTHS:

        after = cross_split_groups(cleaned, length)

        assert after == 0, (
            f"{species}: cross-split overlap remains "
            f"at {length} bp"
        )

        reports.append({
            "species": species,
            "length_bp": length,
            "cross_split_groups_before": before[length],
            "cross_split_groups_after": after,
            "pairs_before": original_pairs,
            "pairs_after": cleaned_pairs,
            "pairs_removed": original_pairs - cleaned_pairs,
            "train_pairs": int(counts.loc["train", 1]),
            "val_pairs": int(counts.loc["val", 1]),
            "test_pairs": int(counts.loc["test", 1]),
        })

    # Write only after all checks for this species pass.
    OUT.mkdir(parents=True, exist_ok=True)

    cleaned_path = (
        OUT / f"{species}_matched_201bp_cleaned.tsv.gz"
    )

    cleaned.to_csv(
        cleaned_path,
        sep="\t",
        compression="gzip",
        index=False,
    )

    removed_path = OUT / f"{species}_removed_pairs.tsv"

    pd.DataFrame(
        removed_records,
        columns=[
            "species",
            "pair_id",
            "split",
            "conflicting_retained_splits",
        ],
    ).to_csv(
        removed_path,
        sep="\t",
        index=False,
    )

    print("Cleaned pairs:", cleaned_pairs)
    print("Removed pairs:", original_pairs - cleaned_pairs)
    print("Test set unchanged: PASS")
    print("51/101/201-bp cross-split leakage: PASS")
    print("Cleaned dataset:", cleaned_path)

    return reports


def main():

    all_reports = []

    for species, source in SOURCES.items():
        all_reports.extend(
            process_species(species, source)
        )

    summary = pd.DataFrame(all_reports)

    summary_path = OUT / "cross_split_cleanup_summary.tsv"

    summary.to_csv(
        summary_path,
        sep="\t",
        index=False,
    )

    print("\n===== FINAL CLEANUP SUMMARY =====")
    print(summary.to_string(index=False))

    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
