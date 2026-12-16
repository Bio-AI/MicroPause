#!/usr/bin/env python
# Required Conda environment: ruiyan
#SBATCH --job-name=ecoli_dataset_qc
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=workflow/01_ecoli/00_logs/16_audit_matched_dataset_%j.log
#SBATCH --open-mode=truncate

import sys
sys.dont_write_bytecode = True

import csv
import gzip
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = (Path(__file__).resolve().parents[2] / '01_ecoli')

CNN_FILE = (
    ROOT
    / "13_matched_dataset"
    / "Ecoli_4profile_support_ge2.CNN_dataset.tsv.gz"
)

PAIR_FILE = (
    ROOT
    / "13_matched_dataset"
    / "Ecoli_4profile_support_ge2.matched_pairs.tsv.gz"
)

MATCH_SUMMARY_FILE = (
    ROOT
    / "13_matched_dataset"
    / "matched_dataset_summary.tsv"
)

SOURCE_POSITIVE_FILE = (
    ROOT
    / "11_block_split"
    / "Ecoli_4profile_support_ge2.split_positive_201bp.tsv.gz"
)

EDGE_FILE = (
    ROOT
    / "12_negative_candidates"
    / "Ecoli_4profile_support_ge2.negative_candidate_edges.tsv.gz"
)

BLOCK_FILE = (
    ROOT
    / "11_block_split"
    / "block_assignments.tsv"
)

REF_FILE = (
    ROOT
    / "00_reference"
    / "Ecoli_MG1655_NC_000913.3.fa"
)

OUT_DIR = (
    ROOT
    / "14_dataset_qc"
)

OUT_FILE = (
    OUT_DIR
    / "dataset_qc.tsv"
)


CHROM = "NC_000913.3"

GENOME_LENGTH = 4_641_652
BLOCK_SIZE = 50_000

TOTAL_BLOCKS = (
    GENOME_LENGTH
    + BLOCK_SIZE
    - 1
) // BLOCK_SIZE

FLANK = 100

NEGATIVE_DISTANCE_MIN = 300
NEGATIVE_DISTANCE_MAX = 320

SAMPLES = [
    "SRR24324338",
    "SRR24324339",
    "SRR24324340",
    "SRR1232430",
]


OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


checks = []


def add(
    name,
    value,
    expected,
    ok,
):

    checks.append(
        {
            "check": name,
            "value": value,
            "expected": expected,
            "status": (
                "PASS"
                if ok
                else "FAIL"
            ),
        }
    )


def add_info(
    name,
    value,
    note,
):

    checks.append(
        {
            "check": name,
            "value": value,
            "expected": note,
            "status": "INFO",
        }
    )


def require_columns(
    df,
    name,
    required,
):

    missing = (
        set(required)
        - set(df.columns)
    )

    if missing:

        raise RuntimeError(
            f"{name}: missing columns "
            f"{sorted(missing)}"
        )


def reverse_complement(seq):

    return seq.translate(
        str.maketrans(
            "ACGT",
            "TGCA",
        )
    )[::-1]


def canonical(seq):

    seq = str(seq).upper()

    return min(
        seq,
        reverse_complement(
            seq
        ),
    )


def circular_position(pos):

    return (
        (int(pos) - 1)
        % GENOME_LENGTH
    ) + 1


def block_id(pos):

    pos = circular_position(
        pos
    )

    return (
        (pos - 1)
        // BLOCK_SIZE
    ) + 1


def touched_blocks(center):

    return sorted(
        {
            block_id(
                circular_position(
                    int(center)
                    + offset
                )
            )
            for offset
            in range(
                -FLANK,
                FLANK + 1,
            )
        }
    )


def parse_reported_blocks(value):

    text = str(
        value
    ).strip()

    if not text:

        return []

    return sorted(
        int(
            x
        )
        for x
        in text.split(",")
    )


def load_genome():

    parts = []

    with REF_FILE.open() as handle:

        for line in handle:

            line = (
                line.strip()
            )

            if not line:
                continue

            if line.startswith(">"):
                continue

            parts.append(
                line.upper()
            )

    genome = "".join(
        parts
    )

    if (
        len(genome)
        != GENOME_LENGTH
    ):

        raise RuntimeError(
            "Genome length mismatch: "
            f"{len(genome)} != "
            f"{GENOME_LENGTH}"
        )

    bad = (
        set(genome)
        - set("ACGT")
    )

    if bad:

        raise RuntimeError(
            "Unexpected reference bases: "
            f"{sorted(bad)}"
        )

    return genome


def extract_201bp(
    genome,
    center,
    strand,
):

    raw = "".join(
        genome[
            circular_position(
                int(center)
                + offset
            )
            - 1
        ]
        for offset
        in range(
            -FLANK,
            FLANK + 1,
        )
    )

    if strand == "+":

        sequence = raw

    elif strand == "-":

        sequence = (
            reverse_complement(
                raw
            )
        )

    else:

        raise RuntimeError(
            f"Invalid strand: {strand}"
        )

    if len(sequence) != 201:

        raise RuntimeError(
            "Reference-extracted "
            "sequence length != 201"
        )

    return sequence


print(
    "============================================================"
)
print(
    "05_zanting - E. coli"
)
print(
    "Step 16: final matched-dataset QC"
)
print(
    "============================================================"
)


#
# ============================================================
# Load all independent sources
# ============================================================
#

cnn = pd.read_csv(
    CNN_FILE,
    sep="\t",
)

pairs = pd.read_csv(
    PAIR_FILE,
    sep="\t",
)

source_positives = pd.read_csv(
    SOURCE_POSITIVE_FILE,
    sep="\t",
)

blocks = pd.read_csv(
    BLOCK_FILE,
    sep="\t",
)

match_summary = pd.read_csv(
    MATCH_SUMMARY_FILE,
    sep="\t",
    dtype=str,
)

genome = load_genome()


require_columns(
    cnn,
    "CNN dataset",
    [
        "pair_id",
        "split",
        "label",
        "class",
        "chrom",
        "position_1based",
        "strand",
        "sequence_201bp",
    ],
)

require_columns(
    pairs,
    "matched pair table",
    [
        "pair_id",
        "positive_id",
        "split",
        "strand",
        "positive_support",
        "supporter_profiles",
        "positive_position_1based",
        "negative_position_1based",
        "direction",
        "distance",
        "negative_center_block",
        "negative_window_blocks",
        "positive_sequence_201bp",
        "negative_sequence_201bp",
    ],
)

require_columns(
    source_positives,
    "source positive file",
    [
        "chrom",
        "position_1based",
        "strand",
        "support",
        "split",
        "sequence_201bp",
        *[
            f"{sample}_present"
            for sample
            in SAMPLES
        ],
    ],
)

require_columns(
    blocks,
    "block assignment",
    [
        "block_id",
        "start_1based",
        "end_1based",
        "split",
    ],
)

require_columns(
    match_summary,
    "matched dataset summary",
    [
        "metric",
        "value",
    ],
)


summary_map = dict(
    zip(
        match_summary[
            "metric"
        ],
        match_summary[
            "value"
        ],
    )
)


def summary_int(key):

    if key not in summary_map:

        raise RuntimeError(
            f"Summary metric missing: {key}"
        )

    return int(
        summary_map[
            key
        ]
    )


block_to_split = dict(
    zip(
        blocks[
            "block_id"
        ].astype(int),
        blocks[
            "split"
        ],
    )
)


expected_block_ids = set(
    range(
        1,
        TOTAL_BLOCKS + 1,
    )
)

add(
    "block_assignment_complete",
    len(
        block_to_split
    ),
    TOTAL_BLOCKS,
    (
        set(
            block_to_split
        )
        == expected_block_ids
    ),
)


#
# ============================================================
# 1. Basic file-size and missing-value consistency
# ============================================================
#

pair_n = len(
    pairs
)

cnn_n = len(
    cnn
)

source_positive_n = len(
    source_positives
)


add(
    "cnn_rows_equal_two_per_pair",
    cnn_n,
    pair_n * 2,
    cnn_n == pair_n * 2,
)

add(
    "cnn_unique_pair_ids_equal_pair_table_rows",
    int(
        cnn[
            "pair_id"
        ].nunique()
    ),
    pair_n,
    (
        cnn[
            "pair_id"
        ].nunique()
        == pair_n
    ),
)

add(
    "pair_table_unique_pair_ids",
    int(
        pairs[
            "pair_id"
        ].nunique()
    ),
    pair_n,
    (
        pairs[
            "pair_id"
        ].nunique()
        == pair_n
    ),
)

add(
    "pair_table_unique_positive_ids",
    int(
        pairs[
            "positive_id"
        ].nunique()
    ),
    pair_n,
    (
        pairs[
            "positive_id"
        ].nunique()
        == pair_n
    ),
)

add(
    "cnn_missing_values",
    int(
        cnn.isna().sum().sum()
    ),
    0,
    (
        cnn.isna().sum().sum()
        == 0
    ),
)

add(
    "pair_table_missing_values",
    int(
        pairs.isna().sum().sum()
    ),
    0,
    (
        pairs.isna().sum().sum()
        == 0
    ),
)


#
# ============================================================
# 2. Step 15 summary consistency
# ============================================================
#

add(
    "summary_matched_pairs",
    summary_int(
        "matched_pairs"
    ),
    pair_n,
    (
        summary_int(
            "matched_pairs"
        )
        == pair_n
    ),
)

add(
    "summary_final_leakage_free_matching",
    summary_int(
        "final_leakage_free_matching"
    ),
    pair_n,
    (
        summary_int(
            "final_leakage_free_matching"
        )
        == pair_n
    ),
)

add(
    "summary_final_dataset_rows",
    summary_int(
        "final_dataset_rows"
    ),
    cnn_n,
    (
        summary_int(
            "final_dataset_rows"
        )
        == cnn_n
    ),
)

add(
    "summary_original_positive_total",
    summary_int(
        "original_positive_total"
    ),
    source_positive_n,
    (
        summary_int(
            "original_positive_total"
        )
        == source_positive_n
    ),
)

computed_unmatched = (
    source_positive_n
    - pair_n
)

add(
    "summary_unmatched_positives",
    summary_int(
        "unmatched_positives"
    ),
    computed_unmatched,
    (
        summary_int(
            "unmatched_positives"
        )
        == computed_unmatched
    ),
)

baseline = summary_int(
    "baseline_maximum_matching"
)

final_matching = summary_int(
    "final_leakage_free_matching"
)

reported_loss = summary_int(
    "pairs_lost_to_leakage_guard"
)

add(
    "summary_leakage_guard_arithmetic",
    reported_loss,
    (
        baseline
        - final_matching
    ),
    (
        reported_loss
        ==
        baseline
        - final_matching
    ),
)


#
# ============================================================
# 3. Labels, classes, chromosome and split balance
# ============================================================
#

label_values = set(
    cnn[
        "label"
    ].astype(int)
)

add(
    "labels_are_only_0_and_1",
    ",".join(
        str(x)
        for x
        in sorted(
            label_values
        )
    ),
    "0,1",
    label_values
    == {0, 1},
)


bad_class_label = int(
    (
        (
            (cnn["label"] == 1)
            &
            (cnn["class"] != "pause")
        )
        |
        (
            (cnn["label"] == 0)
            &
            (cnn["class"] != "nonpause")
        )
    ).sum()
)

add(
    "class_label_mismatch",
    bad_class_label,
    0,
    bad_class_label == 0,
)


bad_chrom = int(
    (
        cnn[
            "chrom"
        ]
        != CHROM
    ).sum()
)

add(
    "unexpected_chromosome_rows",
    bad_chrom,
    0,
    bad_chrom == 0,
)


valid_splits = {
    "train",
    "val",
    "test",
}

add(
    "cnn_split_values_valid",
    ",".join(
        sorted(
            set(
                cnn[
                    "split"
                ]
            )
        )
    ),
    "test,train,val",
    (
        set(
            cnn[
                "split"
            ]
        )
        <= valid_splits
    ),
)

add(
    "pair_split_values_valid",
    ",".join(
        sorted(
            set(
                pairs[
                    "split"
                ]
            )
        )
    ),
    "test,train,val",
    (
        set(
            pairs[
                "split"
            ]
        )
        <= valid_splits
    ),
)


pair_split_counts = (
    pairs[
        "split"
    ].value_counts()
)


for split in [
    "train",
    "val",
    "test",
]:

    expected = int(
        pair_split_counts.get(
            split,
            0,
        )
    )

    subset = cnn[
        cnn[
            "split"
        ]
        == split
    ]

    positive_n = int(
        (
            subset[
                "label"
            ]
            == 1
        ).sum()
    )

    negative_n = int(
        (
            subset[
                "label"
            ]
            == 0
        ).sum()
    )


    add(
        f"{split}_positive_rows_match_pairs",
        positive_n,
        expected,
        positive_n == expected,
    )

    add(
        f"{split}_negative_rows_match_pairs",
        negative_n,
        expected,
        negative_n == expected,
    )


#
# ============================================================
# 4. Basic sequence QC
# ============================================================
#

sequence = (
    cnn[
        "sequence_201bp"
    ]
    .astype(str)
    .str.upper()
)


sequence_lengths = (
    sequence.str.len()
)

add(
    "all_sequences_length_201",
    int(
        (
            sequence_lengths
            == 201
        ).sum()
    ),
    cnn_n,
    bool(
        (
            sequence_lengths
            == 201
        ).all()
    ),
)


valid_alphabet = (
    sequence.map(
        lambda x:
            set(x)
            <= set("ACGT")
    )
)

add(
    "all_sequences_ACGT_only",
    int(
        valid_alphabet.sum()
    ),
    cnn_n,
    bool(
        valid_alphabet.all()
    ),
)


duplicate_rows = int(
    sequence.duplicated(
        keep=False
    ).sum()
)

duplicate_groups = int(
    (
        sequence.value_counts()
        > 1
    ).sum()
)

add_info(
    "exact_duplicate_sequence_rows",
    duplicate_rows,
    "descriptive_only_same_split_duplicates_allowed",
)

add_info(
    "exact_duplicate_sequence_groups",
    duplicate_groups,
    "descriptive_only_same_split_duplicates_allowed",
)


#
# ============================================================
# 5. Cross-split exact / reverse-complement leakage
# ============================================================
#

sequence_tmp = cnn[
    [
        "split",
        "sequence_201bp",
    ]
].copy()

sequence_tmp[
    "sequence_201bp"
] = (
    sequence_tmp[
        "sequence_201bp"
    ]
    .astype(str)
    .str.upper()
)


exact_split_n = (
    sequence_tmp.groupby(
        "sequence_201bp"
    )[
        "split"
    ]
    .nunique()
)

cross_split_exact = int(
    (
        exact_split_n
        > 1
    ).sum()
)

add(
    "exact_sequences_across_splits",
    cross_split_exact,
    0,
    cross_split_exact == 0,
)


sequence_tmp[
    "canonical"
] = (
    sequence_tmp[
        "sequence_201bp"
    ].map(
        canonical
    )
)

canonical_split_n = (
    sequence_tmp.groupby(
        "canonical"
    )[
        "split"
    ]
    .nunique()
)

cross_split_canonical = int(
    (
        canonical_split_n
        > 1
    ).sum()
)

add(
    "reverse_complement_equivalent_sequences_across_splits",
    cross_split_canonical,
    0,
    cross_split_canonical == 0,
)


#
# ============================================================
# 6. Positive-negative sequence conflicts
# ============================================================
#

positive_sequences = set(
    cnn.loc[
        cnn[
            "label"
        ]
        == 1,
        "sequence_201bp",
    ]
    .astype(str)
    .str.upper()
)

negative_sequences = set(
    cnn.loc[
        cnn[
            "label"
        ]
        == 0,
        "sequence_201bp",
    ]
    .astype(str)
    .str.upper()
)


positive_negative_exact = len(
    positive_sequences
    &
    negative_sequences
)

add(
    "positive_negative_exact_sequence_overlap",
    positive_negative_exact,
    0,
    positive_negative_exact == 0,
)


positive_canonical = {
    canonical(x)
    for x
    in positive_sequences
}

negative_canonical = {
    canonical(x)
    for x
    in negative_sequences
}

positive_negative_canonical = len(
    positive_canonical
    &
    negative_canonical
)

add_info(
    "positive_negative_exact_or_RC_overlap",
    positive_negative_canonical,
    "descriptive_only_not_a_frozen_exclusion_rule",
)


#
# ============================================================
# 7. Pair integrity inside CNN dataset
# ============================================================
#

pair_size = (
    cnn.groupby(
        "pair_id"
    ).size()
)

bad_pair_size = int(
    (
        pair_size
        != 2
    ).sum()
)

add(
    "pairs_not_exactly_two_rows",
    bad_pair_size,
    0,
    bad_pair_size == 0,
)


pair_labels = (
    cnn.groupby(
        "pair_id"
    )[
        "label"
    ]
    .apply(
        lambda x:
            tuple(
                sorted(
                    int(v)
                    for v
                    in x.tolist()
                )
            )
    )
)

bad_pair_labels = int(
    (
        pair_labels
        != (0, 1)
    ).sum()
)

add(
    "pairs_without_one_pause_one_nonpause",
    bad_pair_labels,
    0,
    bad_pair_labels == 0,
)


pair_classes = (
    cnn.groupby(
        "pair_id"
    )[
        "class"
    ]
    .apply(
        lambda x:
            tuple(
                sorted(
                    x.tolist()
                )
            )
    )
)

bad_pair_classes = int(
    (
        pair_classes
        != (
            "nonpause",
            "pause",
        )
    ).sum()
)

add(
    "pairs_without_one_pause_one_nonpause_class",
    bad_pair_classes,
    0,
    bad_pair_classes == 0,
)


pair_splits = (
    cnn.groupby(
        "pair_id"
    )[
        "split"
    ]
    .nunique()
)

bad_pair_splits = int(
    (
        pair_splits
        != 1
    ).sum()
)

add(
    "matched_pairs_across_splits",
    bad_pair_splits,
    0,
    bad_pair_splits == 0,
)


pair_strands = (
    cnn.groupby(
        "pair_id"
    )[
        "strand"
    ]
    .nunique()
)

bad_pair_strands = int(
    (
        pair_strands
        != 1
    ).sum()
)

add(
    "matched_pairs_with_different_strands",
    bad_pair_strands,
    0,
    bad_pair_strands == 0,
)


#
# ============================================================
# 8. Pair table <-> CNN dataset agreement
# ============================================================
#

cnn_ids = set(
    cnn[
        "pair_id"
    ]
)

pair_ids = set(
    pairs[
        "pair_id"
    ]
)

add(
    "pair_ids_only_in_cnn",
    len(
        cnn_ids
        - pair_ids
    ),
    0,
    len(
        cnn_ids
        - pair_ids
    )
    == 0,
)

add(
    "pair_ids_only_in_pair_table",
    len(
        pair_ids
        - cnn_ids
    ),
    0,
    len(
        pair_ids
        - cnn_ids
    )
    == 0,
)


cnn_positive = (
    cnn[
        cnn[
            "label"
        ]
        == 1
    ]
    .set_index(
        "pair_id"
    )
)

cnn_negative = (
    cnn[
        cnn[
            "label"
        ]
        == 0
    ]
    .set_index(
        "pair_id"
    )
)

pair_indexed = (
    pairs.set_index(
        "pair_id"
    )
)


pos_seq_mismatch = int(
    (
        pair_indexed[
            "positive_sequence_201bp"
        ].astype(str)
        !=
        cnn_positive[
            "sequence_201bp"
        ].reindex(
            pair_indexed.index
        ).astype(str)
    ).sum()
)

neg_seq_mismatch = int(
    (
        pair_indexed[
            "negative_sequence_201bp"
        ].astype(str)
        !=
        cnn_negative[
            "sequence_201bp"
        ].reindex(
            pair_indexed.index
        ).astype(str)
    ).sum()
)

add(
    "positive_sequence_mismatch_between_files",
    pos_seq_mismatch,
    0,
    pos_seq_mismatch == 0,
)

add(
    "negative_sequence_mismatch_between_files",
    neg_seq_mismatch,
    0,
    neg_seq_mismatch == 0,
)


pos_coord_mismatch = int(
    (
        pair_indexed[
            "positive_position_1based"
        ].astype(int)
        !=
        cnn_positive[
            "position_1based"
        ].reindex(
            pair_indexed.index
        ).astype(int)
    ).sum()
)

neg_coord_mismatch = int(
    (
        pair_indexed[
            "negative_position_1based"
        ].astype(int)
        !=
        cnn_negative[
            "position_1based"
        ].reindex(
            pair_indexed.index
        ).astype(int)
    ).sum()
)

add(
    "positive_coordinate_mismatch_between_files",
    pos_coord_mismatch,
    0,
    pos_coord_mismatch == 0,
)

add(
    "negative_coordinate_mismatch_between_files",
    neg_coord_mismatch,
    0,
    neg_coord_mismatch == 0,
)


#
# ============================================================
# 9. Pair table <-> original Step 13 positives
# ============================================================
#

source_positives = (
    source_positives.copy()
)

source_positives[
    "positive_id"
] = (
    source_positives.apply(
        lambda row:
            (
                f"{row['chrom']}:"
                f"{int(row['position_1based'])}:"
                f"{row['strand']}"
            ),
        axis=1,
    )
)

source_indexed = (
    source_positives.set_index(
        "positive_id"
    )
)


unknown_positive_ids = (
    set(
        pairs[
            "positive_id"
        ]
    )
    -
    set(
        source_indexed.index
    )
)

add(
    "matched_positive_ids_missing_from_step13",
    len(
        unknown_positive_ids
    ),
    0,
    len(
        unknown_positive_ids
    )
    == 0,
)


source_positive_mismatch = 0
support_mismatch = 0
supporter_profile_mismatch = 0


for row in pairs.itertuples(
    index=False
):

    if (
        row.positive_id
        not in source_indexed.index
    ):

        continue


    source = (
        source_indexed.loc[
            row.positive_id
        ]
    )


    if (
        int(
            source[
                "position_1based"
            ]
        )
        != int(
            row.positive_position_1based
        )
        or
        source[
            "strand"
        ]
        != row.strand
        or
        source[
            "split"
        ]
        != row.split
        or
        str(
            source[
                "sequence_201bp"
            ]
        ).upper()
        != str(
            row.positive_sequence_201bp
        ).upper()
    ):

        source_positive_mismatch += 1


    if (
        int(
            source[
                "support"
            ]
        )
        != int(
            row.positive_support
        )
    ):

        support_mismatch += 1


    expected_supporters = [
        sample
        for sample
        in SAMPLES
        if int(
            source[
                f"{sample}_present"
            ]
        )
        == 1
    ]


    observed_supporters = [
        x
        for x
        in str(
            row.supporter_profiles
        ).split(",")
        if x
    ]


    if (
        expected_supporters
        != observed_supporters
    ):

        supporter_profile_mismatch += 1


add(
    "matched_positive_metadata_mismatch_vs_step13",
    source_positive_mismatch,
    0,
    source_positive_mismatch == 0,
)

add(
    "positive_support_mismatch_vs_step13",
    support_mismatch,
    0,
    support_mismatch == 0,
)

add(
    "supporter_profiles_mismatch_vs_step13",
    supporter_profile_mismatch,
    0,
    supporter_profile_mismatch == 0,
)


#
# ============================================================
# 10. Selected matches must exist in Step 14 candidate edges
# ============================================================
#

selected_edges = {}

for row in pairs.itertuples(
    index=False
):

    key = (
        row.positive_id,
        row.strand,
        int(
            row.negative_position_1based
        ),
    )

    if key in selected_edges:

        raise RuntimeError(
            "Duplicate selected edge key "
            f"in pair table: {key}"
        )

    selected_edges[
        key
    ] = {
        "direction":
            row.direction,

        "distance":
            int(
                row.distance
            ),

        "negative_center_block":
            int(
                row.negative_center_block
            ),

        "negative_window_blocks":
            parse_reported_blocks(
                row.negative_window_blocks
            ),

        "positive_support":
            int(
                row.positive_support
            ),

        "supporter_profiles":
            str(
                row.supporter_profiles
            ),
    }


found_selected_edges = set()

edge_metadata_mismatch = 0
duplicate_selected_edge_hits = 0


with gzip.open(
    EDGE_FILE,
    "rt",
) as handle:

    reader = csv.DictReader(
        handle,
        delimiter="\t",
    )

    for row in reader:

        key = (
            row[
                "positive_id"
            ],
            row[
                "strand"
            ],
            int(
                row[
                    "negative_position_1based"
                ]
            ),
        )

        if (
            key
            not in selected_edges
        ):

            continue


        if key in found_selected_edges:

            duplicate_selected_edge_hits += 1

            continue


        found_selected_edges.add(
            key
        )


        expected = (
            selected_edges[
                key
            ]
        )


        if (
            row[
                "direction"
            ]
            != expected[
                "direction"
            ]
            or
            int(
                row[
                    "distance"
                ]
            )
            != expected[
                "distance"
            ]
            or
            int(
                row[
                    "negative_center_block"
                ]
            )
            != expected[
                "negative_center_block"
            ]
            or
            parse_reported_blocks(
                row[
                    "negative_window_blocks"
                ]
            )
            != expected[
                "negative_window_blocks"
            ]
            or
            int(
                row[
                    "positive_support"
                ]
            )
            != expected[
                "positive_support"
            ]
            or
            row[
                "supporter_profiles"
            ]
            != expected[
                "supporter_profiles"
            ]
        ):

            edge_metadata_mismatch += 1


missing_selected_edges = (
    set(
        selected_edges
    )
    -
    found_selected_edges
)


add(
    "selected_pairs_missing_from_step14_candidates",
    len(
        missing_selected_edges
    ),
    0,
    len(
        missing_selected_edges
    )
    == 0,
)

add(
    "selected_candidate_edge_metadata_mismatch",
    edge_metadata_mismatch,
    0,
    edge_metadata_mismatch == 0,
)

add(
    "duplicate_selected_candidate_edges_in_step14",
    duplicate_selected_edge_hits,
    0,
    duplicate_selected_edge_hits == 0,
)


#
# ============================================================
# 11. Independent reference sequence verification
# ============================================================
#

positive_reference_mismatch = 0
negative_reference_mismatch = 0


for row in pairs.itertuples(
    index=False
):

    expected_positive = (
        extract_201bp(
            genome,
            row.positive_position_1based,
            row.strand,
        )
    )

    expected_negative = (
        extract_201bp(
            genome,
            row.negative_position_1based,
            row.strand,
        )
    )


    if (
        expected_positive
        != str(
            row.positive_sequence_201bp
        ).upper()
    ):

        positive_reference_mismatch += 1


    if (
        expected_negative
        != str(
            row.negative_sequence_201bp
        ).upper()
    ):

        negative_reference_mismatch += 1


add(
    "positive_sequence_mismatch_vs_reference",
    positive_reference_mismatch,
    0,
    positive_reference_mismatch == 0,
)

add(
    "negative_sequence_mismatch_vs_reference",
    negative_reference_mismatch,
    0,
    negative_reference_mismatch == 0,
)


#
# ============================================================
# 12. Independent block/split-window verification
# ============================================================
#

bad_positive_centers = 0
bad_negative_centers = 0

bad_positive_windows = 0
bad_negative_windows = 0

negative_center_block_mismatch = 0
negative_window_blocks_mismatch = 0


for row in pairs.itertuples(
    index=False
):

    split = row.split

    positive_block = (
        block_id(
            row.positive_position_1based
        )
    )

    negative_block = (
        block_id(
            row.negative_position_1based
        )
    )

    positive_window_blocks = (
        touched_blocks(
            row.positive_position_1based
        )
    )

    negative_window_blocks = (
        touched_blocks(
            row.negative_position_1based
        )
    )


    if (
        block_to_split.get(
            positive_block
        )
        != split
    ):

        bad_positive_centers += 1


    if (
        block_to_split.get(
            negative_block
        )
        != split
    ):

        bad_negative_centers += 1


    if not all(
        block_to_split.get(
            block
        )
        == split
        for block
        in positive_window_blocks
    ):

        bad_positive_windows += 1


    if not all(
        block_to_split.get(
            block
        )
        == split
        for block
        in negative_window_blocks
    ):

        bad_negative_windows += 1


    if (
        int(
            row.negative_center_block
        )
        != negative_block
    ):

        negative_center_block_mismatch += 1


    if (
        parse_reported_blocks(
            row.negative_window_blocks
        )
        != negative_window_blocks
    ):

        negative_window_blocks_mismatch += 1


add(
    "positive_centers_in_wrong_split",
    bad_positive_centers,
    0,
    bad_positive_centers == 0,
)

add(
    "negative_centers_in_wrong_split",
    bad_negative_centers,
    0,
    bad_negative_centers == 0,
)

add(
    "positive_201bp_windows_touching_other_split",
    bad_positive_windows,
    0,
    bad_positive_windows == 0,
)

add(
    "negative_201bp_windows_touching_other_split",
    bad_negative_windows,
    0,
    bad_negative_windows == 0,
)

add(
    "negative_center_block_metadata_mismatch",
    negative_center_block_mismatch,
    0,
    negative_center_block_mismatch == 0,
)

add(
    "negative_window_blocks_metadata_mismatch",
    negative_window_blocks_mismatch,
    0,
    negative_window_blocks_mismatch == 0,
)


#
# ============================================================
# 13. Unique centers
# ============================================================
#

unique_negative_centers = (
    pairs[
        [
            "strand",
            "negative_position_1based",
        ]
    ]
    .drop_duplicates()
)

unique_positive_ids = int(
    pairs[
        "positive_id"
    ].nunique()
)

add(
    "unique_negative_centers",
    len(
        unique_negative_centers
    ),
    pair_n,
    (
        len(
            unique_negative_centers
        )
        == pair_n
    ),
)

add(
    "unique_matched_positive_ids",
    unique_positive_ids,
    pair_n,
    unique_positive_ids == pair_n,
)


#
# ============================================================
# 14. Distance / direction / coordinate reconstruction
# ============================================================
#

bad_distance = int(
    (
        ~pairs[
            "distance"
        ].between(
            NEGATIVE_DISTANCE_MIN,
            NEGATIVE_DISTANCE_MAX,
        )
    ).sum()
)

add(
    "negative_distance_outside_300_320bp",
    bad_distance,
    0,
    bad_distance == 0,
)


invalid_direction = 0
coordinate_mismatch = 0


for row in pairs.itertuples(
    index=False
):

    positive_pos = int(
        row.positive_position_1based
    )

    negative_pos = int(
        row.negative_position_1based
    )

    distance = int(
        row.distance
    )

    strand = row.strand

    direction = row.direction


    if direction not in {
        "upstream",
        "downstream",
    }:

        invalid_direction += 1
        continue


    if strand == "+":

        if direction == "upstream":

            expected_negative = (
                circular_position(
                    positive_pos
                    - distance
                )
            )

        else:

            expected_negative = (
                circular_position(
                    positive_pos
                    + distance
                )
            )


    elif strand == "-":

        if direction == "upstream":

            expected_negative = (
                circular_position(
                    positive_pos
                    + distance
                )
            )

        else:

            expected_negative = (
                circular_position(
                    positive_pos
                    - distance
                )
            )


    else:

        coordinate_mismatch += 1
        continue


    if (
        expected_negative
        != negative_pos
    ):

        coordinate_mismatch += 1


add(
    "invalid_direction_values",
    invalid_direction,
    0,
    invalid_direction == 0,
)

add(
    "distance_direction_coordinate_mismatch",
    coordinate_mismatch,
    0,
    coordinate_mismatch == 0,
)


#
# ============================================================
# 15. Independent summary metrics
# ============================================================
#

pause_rows = int(
    (
        cnn[
            "label"
        ]
        == 1
    ).sum()
)

nonpause_rows = int(
    (
        cnn[
            "label"
        ]
        == 0
    ).sum()
)

add(
    "summary_pause_rows",
    summary_int(
        "pause_rows"
    ),
    pause_rows,
    (
        summary_int(
            "pause_rows"
        )
        == pause_rows
    ),
)

add(
    "summary_nonpause_rows",
    summary_int(
        "nonpause_rows"
    ),
    nonpause_rows,
    (
        summary_int(
            "nonpause_rows"
        )
        == nonpause_rows
    ),
)


for split in [
    "train",
    "val",
    "test",
]:

    computed = int(
        (
            pairs[
                "split"
            ]
            == split
        ).sum()
    )

    add(
        f"summary_{split}_pairs",
        summary_int(
            f"{split}_pairs"
        ),
        computed,
        (
            summary_int(
                f"{split}_pairs"
            )
            == computed
        ),
    )


for strand, metric in [
    (
        "+",
        "plus_pairs",
    ),
    (
        "-",
        "minus_pairs",
    ),
]:

    computed = int(
        (
            pairs[
                "strand"
            ]
            == strand
        ).sum()
    )

    add(
        f"summary_{metric}",
        summary_int(
            metric
        ),
        computed,
        (
            summary_int(
                metric
            )
            == computed
        ),
    )


for support in [
    2,
    3,
    4,
]:

    computed = int(
        (
            pairs[
                "positive_support"
            ]
            == support
        ).sum()
    )

    metric = (
        f"support_{support}_pairs"
    )

    add(
        f"summary_{metric}",
        summary_int(
            metric
        ),
        computed,
        (
            summary_int(
                metric
            )
            == computed
        ),
    )


for direction, metric in [
    (
        "upstream",
        "upstream_negatives",
    ),
    (
        "downstream",
        "downstream_negatives",
    ),
]:

    computed = int(
        (
            pairs[
                "direction"
            ]
            == direction
        ).sum()
    )

    add(
        f"summary_{metric}",
        summary_int(
            metric
        ),
        computed,
        (
            summary_int(
                metric
            )
            == computed
        ),
    )


computed_unique_negative_sequences = int(
    pairs[
        "negative_sequence_201bp"
    ].astype(str)
    .str.upper()
    .nunique()
)

add(
    "summary_unique_negative_sequences",
    summary_int(
        "unique_negative_sequences"
    ),
    computed_unique_negative_sequences,
    (
        summary_int(
            "unique_negative_sequences"
        )
        ==
        computed_unique_negative_sequences
    ),
)


#
# ============================================================
# Final report
# ============================================================
#

result = pd.DataFrame(
    checks
)

result.to_csv(
    OUT_FILE,
    sep="\t",
    index=False,
)


print()

print(
    result.to_string(
        index=False
    )
)

print()


failed = result[
    result[
        "status"
    ]
    == "FAIL"
]


print(
    "Matched pairs:",
    f"{pair_n:,}",
)

print(
    "CNN dataset rows:",
    f"{cnn_n:,}",
)

print(
    "Source Step 13 positives:",
    f"{source_positive_n:,}",
)

print(
    "Unmatched positives:",
    f"{computed_unmatched:,}",
)

print()


if len(failed) == 0:

    print(
        "FINAL DATASET QC: PASS"
    )

else:

    print(
        "FINAL DATASET QC: FAIL"
    )

    print()

    print(
        failed.to_string(
            index=False
        )
    )


print()

print(
    "Wrote:",
    OUT_FILE,
)


if len(failed) != 0:

    raise SystemExit(1)


if __name__ == "__main__":
    pass
