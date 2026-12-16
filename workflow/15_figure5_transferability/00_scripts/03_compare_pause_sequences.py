#!/usr/bin/env python3
"""Compare nucleotide frequencies between jointly detected
and cross-species-missed transcription pause sites.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# 1. Paths and analysis settings
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

FIG2 = ROOT / "12_figure2_micropause_prediction"
FIG5 = ROOT / "15_figure5_transferability"

CLASSIFICATION = (
    FIG5 / "01_site_classification"
    / "transfer_site_classification.tsv.gz"
)

OUT = FIG5 / "02_sequence_comparison"

SPECIES = ("ecoli", "bsub")
GROUPS = ("I", "II")
BASES = ("A", "C", "G", "T")

EXPECTED_TEST = {
    "ecoli": 28588,
    "bsub": 8268,
}

EXPECTED_GROUPS = {
    "ecoli": {"I": 3083, "II": 8936},
    "bsub": {"I": 1579, "II": 2156},
}

LENGTH = 101

# Same centered input window as MicroPause training.
START = (201 - LENGTH) // 2
STOP = START + LENGTH

# -1 = pause nucleotide
# +1 = incoming nucleotide
# There is no position zero.
POSITIONS = np.r_[
    np.arange(-51, 0),
    np.arange(1, 51),
]

assert len(POSITIONS) == LENGTH
assert POSITIONS[50] == -1
assert POSITIONS[51] == 1

KEYS = ["pair_id", "label"]

# ============================================================
# 2. Read existing Figure 5A classification results
# ============================================================

classification = pd.read_csv(
    CLASSIFICATION,
    sep="\t",
    dtype={"pair_id": str},
    usecols=[
        "target_species",
        "pair_id",
        "label",
        "transfer_group",
    ],
)

assert len(classification) == 36856

assert not classification.duplicated([
    "target_species", "pair_id", "label"
]).any()

assert classification["label"].isin([0, 1]).all()

assert classification["transfer_group"].isin(
    ["I", "II", "III", "IV"]
).all()

sequence_sets = []

# ============================================================
# 3. Extract pause sequences and matched background sequences
# ============================================================

for species in SPECIES:

    source = (
        FIG2 / "01_cleaned_datasets"
        / f"{species}_matched_201bp_cleaned.tsv.gz"
    )

    dataset = pd.read_csv(
        source,
        sep="\t",
        dtype={"pair_id": str},
        usecols=[
            "pair_id",
            "label",
            "split",
            "sequence_201bp",
        ],
    )

    test = dataset.loc[
        dataset["split"].eq("test")
    ].copy()

    assert len(test) == EXPECTED_TEST[species]

    assert not test.duplicated(KEYS).any()

    assert test["sequence_201bp"].str.fullmatch(
        "[ACGT]{201}", na=False
    ).all()

    classified = classification.loc[
        classification["target_species"].eq(species)
    ].copy()

    assert len(classified) == len(test)

    # Confirm that Figure 5A and the cleaned test dataset
    # contain exactly the same samples.
    merged = classified.merge(
        test,
        on=KEYS,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    assert merged["_merge"].eq("both").all()

    merged = merged.drop(columns="_merge")

    # Retain the original prediction group of each sample.
    merged = merged.rename(columns={
        "transfer_group": "sample_transfer_group"
    })

    # Select pairs according to the POSITIVE pause group.
    selected_pairs = merged.loc[
        merged["label"].eq(1)
        & merged["sample_transfer_group"].isin(GROUPS),
        ["pair_id", "sample_transfer_group"],
    ].rename(columns={
        "sample_transfer_group": "pause_group"
    })

    assert not selected_pairs["pair_id"].duplicated().any()

    # Each selected pair contributes one pause and
    # its original matched non-pause sequence.
    selected = merged.merge(
        selected_pairs,
        on="pair_id",
        how="inner",
        validate="many_to_one",
    )

    pair_qc = selected.groupby("pair_id")["label"].agg(
        ["size", "sum"]
    )

    assert (
        pair_qc["size"].eq(2)
        & pair_qc["sum"].eq(1)
    ).all()

    selected["sequence_101bp"] = (
        selected["sequence_201bp"].str.slice(START, STOP)
    )

    assert selected["sequence_101bp"].str.fullmatch(
        "[ACGT]{101}", na=False
    ).all()

    selected["sample_type"] = selected["label"].map({
        1: "pause",
        0: "matched_non_pause",
    })

    print(f"\n===== {species}: SELECTED SEQUENCES =====")

    for group in GROUPS:
        for label in (1, 0):

            sub = selected.loc[
                selected["pause_group"].eq(group)
                & selected["label"].eq(label)
            ]

            expected = EXPECTED_GROUPS[species][group]

            assert len(sub) == expected

            sample_type = (
                "pause" if label == 1
                else "matched_non_pause"
            )

            print(
                f"Group {group}: "
                f"{sample_type:20s} "
                f"n={len(sub)}"
            )

    sequence_sets.append(
        selected[[
            "target_species",
            "pair_id",
            "label",
            "sample_type",
            "pause_group",
            "sample_transfer_group",
            "sequence_101bp",
        ]]
    )

sequences = pd.concat(
    sequence_sets,
    ignore_index=True,
)

assert len(sequences) == 31508
assert sequences["label"].eq(1).sum() == 15754
assert sequences["label"].eq(0).sum() == 15754

assert not sequences.duplicated([
    "target_species", "pair_id", "label"
]).any()

print("\nSEQUENCE EXTRACTION QC: PASS")
print("Pause sequences:", 15754)
print("Matched non-pause sequences:", 15754)
print("Total sequences:", len(sequences))
print(f"201bp slice: [{START}:{STOP}]")

# ============================================================
# 4. Calculate position-specific nucleotide frequencies
# ============================================================

def nucleotide_counts(seq_series):

    n = len(seq_series)

    assert n > 0

    encoded = "".join(
        seq_series.tolist()
    ).encode("ascii")

    matrix = np.frombuffer(
        encoded,
        dtype=np.uint8,
    ).reshape(n, LENGTH)

    counts = np.stack([
        (matrix == ord(base)).sum(axis=0)
        for base in BASES
    ])

    assert counts.shape == (4, LENGTH)

    assert np.all(
        counts.sum(axis=0) == n
    )

    return counts


frequency_rows = []
frequency_matrices = {}

for species in SPECIES:
    for group in GROUPS:
        for sample_type in (
            "pause",
            "matched_non_pause",
        ):

            sub = sequences.loc[
                sequences["target_species"].eq(species)
                & sequences["pause_group"].eq(group)
                & sequences["sample_type"].eq(sample_type)
            ]

            n = len(sub)

            counts = nucleotide_counts(
                sub["sequence_101bp"]
            )

            frequencies = counts / n

            assert np.allclose(
                frequencies.sum(axis=0),
                1.0,
            )

            frequency_matrices[
                (species, group, sample_type)
            ] = frequencies

            for i, base in enumerate(BASES):
                for j, position in enumerate(POSITIONS):

                    frequency_rows.append({
                        "target_species": species,
                        "pause_group": group,
                        "sample_type": sample_type,
                        "position": int(position),
                        "nucleotide": base,
                        "n_sequences": n,
                        "nucleotide_count": int(counts[i, j]),
                        "frequency": float(frequencies[i, j]),
                        "percentage": float(
                            100 * frequencies[i, j]
                        ),
                    })

frequencies = pd.DataFrame(frequency_rows)

assert len(frequencies) == 3232

print("\nNUCLEOTIDE FREQUENCY QC: PASS")
print("Frequency records:", len(frequencies))

# ============================================================
# 5. Calculate Group II - Group I frequency differences
# ============================================================

difference_rows = []

for species in SPECIES:

    pause_i = frequency_matrices[
        (species, "I", "pause")
    ]

    pause_ii = frequency_matrices[
        (species, "II", "pause")
    ]

    background_i = frequency_matrices[
        (species, "I", "matched_non_pause")
    ]

    background_ii = frequency_matrices[
        (species, "II", "matched_non_pause")
    ]

    # Differences are expressed in percentage points.
    delta_pause = 100 * (pause_ii - pause_i)

    delta_background = 100 * (
        background_ii - background_i
    )

    assert np.allclose(
        delta_pause.sum(axis=0),
        0,
        atol=1e-10,
    )

    assert np.allclose(
        delta_background.sum(axis=0),
        0,
        atol=1e-10,
    )

    for i, base in enumerate(BASES):
        for j, position in enumerate(POSITIONS):

            difference_rows.append({
                "target_species": species,
                "position": int(position),
                "nucleotide": base,
                "pause_group_I_pct": float(
                    100 * pause_i[i, j]
                ),
                "pause_group_II_pct": float(
                    100 * pause_ii[i, j]
                ),
                "delta_pause_pp": float(
                    delta_pause[i, j]
                ),
                "background_group_I_pct": float(
                    100 * background_i[i, j]
                ),
                "background_group_II_pct": float(
                    100 * background_ii[i, j]
                ),
                "delta_background_pp": float(
                    delta_background[i, j]
                ),
            })

differences = pd.DataFrame(difference_rows)

assert len(differences) == 808

print("\nFREQUENCY DIFFERENCE QC: PASS")
print("Difference records:", len(differences))

# ============================================================
# 6. Save formal result files
# ============================================================

sequences.to_csv(
    OUT / "figure5b_sequence_sets.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip",
)

frequencies.to_csv(
    OUT / "figure5b_nucleotide_frequencies.tsv",
    sep="\t",
    index=False,
    float_format="%.8f",
)

differences.to_csv(
    OUT / "figure5b_frequency_differences.tsv",
    sep="\t",
    index=False,
    float_format="%.8f",
)

# ============================================================
# 7. Report the largest observed pause-sequence differences
# ============================================================

for species in SPECIES:

    sub = differences.loc[
        differences["target_species"].eq(species)
    ].copy()

    sub["absolute_delta"] = (
        sub["delta_pause_pp"].abs()
    )

    top = sub.sort_values(
        "absolute_delta",
        ascending=False,
    ).head(12)

    print(
        f"\n===== {species}: "
        "TOP 12 ABSOLUTE PAUSE FREQUENCY DIFFERENCES ====="
    )

    print(
        top.drop(
            columns=["target_species", "absolute_delta"]
        ).round(3).to_string(index=False)
    )

print("\nFIGURE 5B SEQUENCE COMPARISON: PASS")
print("Selected sequence records:", len(sequences))
print("Nucleotide frequency records:", len(frequencies))
print("Frequency difference records:", len(differences))
print("Output directory:", OUT)
