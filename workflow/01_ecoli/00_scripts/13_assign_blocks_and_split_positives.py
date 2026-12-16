#!/usr/bin/env python
# Required Conda environment: ruiyan
#SBATCH --job-name=ecoli_block_split
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=workflow/01_ecoli/00_logs/13_assign_blocks_and_split_positives_%j.log
#SBATCH --open-mode=truncate

import sys
sys.dont_write_bytecode = True

import csv
import gzip
import random
from collections import Counter, defaultdict
from pathlib import Path


ROOT = (Path(__file__).resolve().parents[2] / '01_ecoli')

IN_FILE = (
    ROOT
    / "10_eligible_positives"
    / "Ecoli_4profile_support_ge2.eligible_positive_201bp.tsv.gz"
)

OUT_DIR = (
    ROOT
    / "11_block_split"
)

BLOCK_FILE = (
    OUT_DIR
    / "block_assignments.tsv"
)

OUT_FILE = (
    OUT_DIR
    / "Ecoli_4profile_support_ge2.split_positive_201bp.tsv.gz"
)

SUMMARY_FILE = (
    OUT_DIR
    / "block_split_summary.tsv"
)


# ============================================================
# Frozen research design
# ============================================================

GENOME_LENGTH = 4_641_652

BLOCK_SIZE = 50_000

SEED = 1

TOTAL_BLOCKS = (
    GENOME_LENGTH
    + BLOCK_SIZE
    - 1
) // BLOCK_SIZE

# Approximately 70% / 15% / 15% by genomic blocks.

TRAIN_BLOCKS_N = 65
VAL_BLOCKS_N = 14
TEST_BLOCKS_N = 14


if (
    TRAIN_BLOCKS_N
    + VAL_BLOCKS_N
    + TEST_BLOCKS_N
    != TOTAL_BLOCKS
):
    raise RuntimeError(
        "Train/val/test block counts "
        "do not sum to total blocks"
    )


OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


COMPLEMENT = str.maketrans(
    "ACGTNacgtn",
    "TGCANtgcan",
)


def reverse_complement(seq):

    return seq.translate(
        COMPLEMENT
    )[::-1]


def canonical_sequence(seq):

    seq = seq.upper()

    rc = reverse_complement(
        seq
    )

    return min(
        seq,
        rc,
    )


def block_of_position(pos):

    if not (
        1 <= pos
        <= GENOME_LENGTH
    ):
        raise RuntimeError(
            f"Coordinate outside genome: {pos}"
        )

    return (
        (pos - 1)
        // BLOCK_SIZE
    ) + 1


def build_block_assignment():

    blocks = list(
        range(
            1,
            TOTAL_BLOCKS + 1,
        )
    )

    rng = random.Random(
        SEED
    )

    rng.shuffle(
        blocks
    )

    train_blocks = set(
        blocks[
            :TRAIN_BLOCKS_N
        ]
    )

    val_blocks = set(
        blocks[
            TRAIN_BLOCKS_N:
            TRAIN_BLOCKS_N
            + VAL_BLOCKS_N
        ]
    )

    test_blocks = set(
        blocks[
            TRAIN_BLOCKS_N
            + VAL_BLOCKS_N:
        ]
    )

    assignment = {}

    for block in train_blocks:
        assignment[block] = "train"

    for block in val_blocks:
        assignment[block] = "val"

    for block in test_blocks:
        assignment[block] = "test"

    if (
        len(assignment)
        != TOTAL_BLOCKS
    ):
        raise RuntimeError(
            "Not all genomic blocks assigned"
        )

    return assignment


def touched_blocks_for_window(
    start,
    end,
    wraps,
):

    if not (
        1 <= start <= GENOME_LENGTH
        and
        1 <= end <= GENOME_LENGTH
    ):
        raise RuntimeError(
            f"Invalid window coordinates: "
            f"{start}-{end}"
        )

    start_block = (
        block_of_position(
            start
        )
    )

    end_block = (
        block_of_position(
            end
        )
    )


    if wraps == 0:

        if start > end:
            raise RuntimeError(
                "Non-wrapping window "
                "has start > end"
            )

        blocks = list(
            range(
                start_block,
                end_block + 1,
            )
        )


    elif wraps == 1:

        if start <= end:
            raise RuntimeError(
                "Origin-wrapping window "
                "does not have start > end"
            )

        blocks = (
            list(
                range(
                    start_block,
                    TOTAL_BLOCKS + 1,
                )
            )
            +
            list(
                range(
                    1,
                    end_block + 1,
                )
            )
        )


    else:

        raise RuntimeError(
            f"Invalid window_wraps_origin: "
            f"{wraps}"
        )


    # Preserve genomic traversal order,
    # but remove accidental duplicates.

    seen = set()
    unique_blocks = []

    for block in blocks:

        if block not in seen:

            unique_blocks.append(
                block
            )

            seen.add(
                block
            )

    return unique_blocks


def cross_split_group_stats(
    records,
    key_function,
):

    groups = defaultdict(
        list
    )

    for record in records:

        groups[
            key_function(
                record
            )
        ].append(
            record
        )


    duplicate_groups = [
        group
        for group
        in groups.values()
        if len(group) > 1
    ]


    cross_split_groups = [
        group
        for group
        in duplicate_groups
        if len(
            {
                r["split"]
                for r in group
            }
        ) > 1
    ]


    affected_ids = {
        r["row_id"]
        for group
        in cross_split_groups
        for r
        in group
    }


    return (
        duplicate_groups,
        cross_split_groups,
        affected_ids,
    )


def main():

    print(
        "============================================================"
    )
    print(
        "05_zanting - E. coli"
    )
    print(
        "Step 13: 50-kb genomic block split "
        "+ leakage guards"
    )
    print(
        "============================================================"
    )

    print(
        "Genome length:",
        GENOME_LENGTH,
    )

    print(
        "Block size:",
        BLOCK_SIZE,
    )

    print(
        "Total blocks:",
        TOTAL_BLOCKS,
    )

    print(
        "Seed:",
        SEED,
    )

    print(
        "Train / val / test blocks:",
        TRAIN_BLOCKS_N,
        VAL_BLOCKS_N,
        TEST_BLOCKS_N,
    )

    print()


    if not IN_FILE.is_file():

        raise RuntimeError(
            f"Missing eligible positive file: "
            f"{IN_FILE}"
        )


    assignment = (
        build_block_assignment()
    )


    input_n = 0

    center_split_before = Counter()

    origin_wrapping_windows = 0

    cross_block_windows = 0
    cross_block_same_split = 0
    cross_split_removed = 0

    boundary_removed_by_split = Counter()

    provisional = []


    # ========================================================
    # Stage 1
    # Block assignment + split-boundary guard
    # ========================================================

    with gzip.open(
        IN_FILE,
        "rt",
    ) as src:

        reader = csv.DictReader(
            src,
            delimiter="\t",
        )

        if reader.fieldnames is None:

            raise RuntimeError(
                "Input file has no header"
            )


        required = {
            "chrom",
            "position_1based",
            "strand",
            "window_start_1based",
            "window_end_1based",
            "window_wraps_origin",
            "sequence_201bp",
        }

        missing = (
            required
            - set(
                reader.fieldnames
            )
        )

        if missing:

            raise RuntimeError(
                "Missing required columns: "
                f"{sorted(missing)}"
            )


        input_fields = (
            reader.fieldnames
        )


        for row_id, row in enumerate(
            reader,
            start=1,
        ):

            input_n += 1


            pos = int(
                row[
                    "position_1based"
                ]
            )

            start = int(
                row[
                    "window_start_1based"
                ]
            )

            end = int(
                row[
                    "window_end_1based"
                ]
            )

            wraps = int(
                row[
                    "window_wraps_origin"
                ]
            )

            sequence = (
                row[
                    "sequence_201bp"
                ]
                .upper()
            )


            if len(sequence) != 201:

                raise RuntimeError(
                    "Sequence length != 201 "
                    f"at row {row_id}"
                )


            if not (
                set(sequence)
                <= set("ACGT")
            ):

                raise RuntimeError(
                    "Non-ACGT sequence "
                    f"at row {row_id}"
                )


            if wraps:

                origin_wrapping_windows += 1


            center_block = (
                block_of_position(
                    pos
                )
            )


            touched_blocks = (
                touched_blocks_for_window(
                    start,
                    end,
                    wraps,
                )
            )


            if (
                center_block
                not in touched_blocks
            ):

                raise RuntimeError(
                    "Center block not in "
                    "window blocks: "
                    f"row={row_id}, "
                    f"center_block={center_block}, "
                    f"window_blocks={touched_blocks}"
                )


            touched_splits = {
                assignment[
                    block
                ]
                for block
                in touched_blocks
            }


            center_split = (
                assignment[
                    center_block
                ]
            )


            center_split_before[
                center_split
            ] += 1


            if (
                len(touched_blocks)
                > 1
            ):

                cross_block_windows += 1


            # Different split labels inside one
            # 201-bp input window create boundary leakage.

            if (
                len(touched_splits)
                > 1
            ):

                cross_split_removed += 1

                boundary_removed_by_split[
                    center_split
                ] += 1

                continue


            # Crossing blocks is allowed when every
            # touched block belongs to the same split.

            if (
                len(touched_blocks)
                > 1
            ):

                cross_block_same_split += 1


            split = next(
                iter(
                    touched_splits
                )
            )


            if (
                split
                != center_split
            ):

                raise RuntimeError(
                    "Center split differs "
                    "from window split"
                )


            provisional.append(
                {
                    "row_id":
                        row_id,

                    "row":
                        row,

                    "split":
                        split,

                    "sequence":
                        sequence,

                    "center_block":
                        center_block,

                    "touched_blocks":
                        touched_blocks,
                }
            )


    provisional_split_counts = Counter(
        r["split"]
        for r
        in provisional
    )


    if (
        input_n
        !=
        len(provisional)
        + cross_split_removed
    ):

        raise RuntimeError(
            "Boundary-guard count "
            "conservation failed"
        )


    # ========================================================
    # Stage 2
    # Exact-sequence cross-split leakage
    # ========================================================

    (
        exact_duplicate_groups,
        exact_cross_split_groups,
        exact_cross_split_ids,
    ) = cross_split_group_stats(
        provisional,
        lambda r:
            r["sequence"],
    )


    # ========================================================
    # Stage 3
    # Exact OR reverse-complement leakage
    #
    # This is the final duplicate/leakage rule.
    # ========================================================

    (
        canonical_duplicate_groups,
        canonical_cross_split_groups,
        canonical_cross_split_ids,
    ) = cross_split_group_stats(
        provisional,
        lambda r:
            canonical_sequence(
                r["sequence"]
            ),
    )


    additional_rc_only_ids = (
        canonical_cross_split_ids
        - exact_cross_split_ids
    )


    duplicate_removed_by_split = Counter(
        r["split"]
        for r
        in provisional
        if (
            r["row_id"]
            in canonical_cross_split_ids
        )
    )


    # Conservative leakage guard:
    # if an exact/RC-equivalent sequence group
    # occurs in more than one split,
    # remove the ENTIRE group from all splits.

    final_records = [
        r
        for r
        in provisional
        if (
            r["row_id"]
            not in canonical_cross_split_ids
        )
    ]


    final_split_counts = Counter(
        r["split"]
        for r
        in final_records
    )

    final_strand_counts = Counter(
        (
            r["split"],
            r["row"]["strand"],
        )
        for r
        in final_records
    )

    final_total = len(
        final_records
    )


    if (
        len(provisional)
        !=
        final_total
        + len(
            canonical_cross_split_ids
        )
    ):

        raise RuntimeError(
            "Duplicate-guard count "
            "conservation failed"
        )


    if (
        input_n
        !=
        cross_split_removed
        + len(
            canonical_cross_split_ids
        )
        + final_total
    ):

        raise RuntimeError(
            "Overall count "
            "conservation failed"
        )


    # ========================================================
    # Final leakage validation
    # ========================================================

    final_sequences = {
        "train": set(),
        "val": set(),
        "test": set(),
    }

    final_canonical = {
        "train": set(),
        "val": set(),
        "test": set(),
    }


    for record in final_records:

        split = (
            record["split"]
        )

        seq = (
            record["sequence"]
        )

        final_sequences[
            split
        ].add(
            seq
        )

        final_canonical[
            split
        ].add(
            canonical_sequence(
                seq
            )
        )


    final_exact_overlap = (
        len(
            final_sequences["train"]
            &
            final_sequences["val"]
        )
        +
        len(
            final_sequences["train"]
            &
            final_sequences["test"]
        )
        +
        len(
            final_sequences["val"]
            &
            final_sequences["test"]
        )
    )


    final_canonical_overlap = (
        len(
            final_canonical["train"]
            &
            final_canonical["val"]
        )
        +
        len(
            final_canonical["train"]
            &
            final_canonical["test"]
        )
        +
        len(
            final_canonical["val"]
            &
            final_canonical["test"]
        )
    )


    if final_exact_overlap != 0:

        raise RuntimeError(
            "Final exact-sequence "
            "cross-split leakage remains"
        )


    if (
        final_canonical_overlap
        != 0
    ):

        raise RuntimeError(
            "Final exact/RC "
            "cross-split leakage remains"
        )


    # ========================================================
    # Only after all validation passes:
    # write official output files
    # ========================================================

    block_tmp = Path(
        str(BLOCK_FILE)
        + ".tmp"
    )

    out_tmp = Path(
        str(OUT_FILE)
        + ".tmp"
    )

    summary_tmp = Path(
        str(SUMMARY_FILE)
        + ".tmp"
    )


    with block_tmp.open(
        "w",
        newline="",
    ) as handle:

        writer = csv.writer(
            handle,
            delimiter="\t",
            lineterminator="\n",
        )

        writer.writerow(
            [
                "block_id",
                "start_1based",
                "end_1based",
                "split",
            ]
        )


        for block in range(
            1,
            TOTAL_BLOCKS + 1,
        ):

            start = (
                (block - 1)
                * BLOCK_SIZE
                + 1
            )

            end = min(
                block
                * BLOCK_SIZE,
                GENOME_LENGTH,
            )

            writer.writerow(
                [
                    block,
                    start,
                    end,
                    assignment[
                        block
                    ],
                ]
            )


    output_fields = (
        input_fields
        + [
            "center_block",
            "window_blocks",
            "split",
        ]
    )


    with gzip.open(
        out_tmp,
        "wt",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=output_fields,
            delimiter="\t",
            lineterminator="\n",
        )

        writer.writeheader()


        for record in final_records:

            out_row = (
                record[
                    "row"
                ].copy()
            )

            out_row.update(
                {
                    "center_block":
                        record[
                            "center_block"
                        ],

                    "window_blocks":
                        ",".join(
                            str(x)
                            for x
                            in record[
                                "touched_blocks"
                            ]
                        ),

                    "split":
                        record[
                            "split"
                        ],
                }
            )

            writer.writerow(
                out_row
            )


    summary = [
        (
            "genome_length",
            GENOME_LENGTH,
        ),
        (
            "block_size",
            BLOCK_SIZE,
        ),
        (
            "total_blocks",
            TOTAL_BLOCKS,
        ),
        (
            "seed",
            SEED,
        ),
        (
            "train_blocks",
            TRAIN_BLOCKS_N,
        ),
        (
            "val_blocks",
            VAL_BLOCKS_N,
        ),
        (
            "test_blocks",
            TEST_BLOCKS_N,
        ),

        (
            "input_eligible_positives",
            input_n,
        ),

        (
            "before_guard_train",
            center_split_before[
                "train"
            ],
        ),
        (
            "before_guard_val",
            center_split_before[
                "val"
            ],
        ),
        (
            "before_guard_test",
            center_split_before[
                "test"
            ],
        ),

        (
            "origin_wrapping_windows",
            origin_wrapping_windows,
        ),

        (
            "windows_crossing_block_boundary",
            cross_block_windows,
        ),
        (
            "cross_block_but_same_split_kept",
            cross_block_same_split,
        ),
        (
            "cross_split_windows_removed",
            cross_split_removed,
        ),

        (
            "boundary_removed_from_train",
            boundary_removed_by_split[
                "train"
            ],
        ),
        (
            "boundary_removed_from_val",
            boundary_removed_by_split[
                "val"
            ],
        ),
        (
            "boundary_removed_from_test",
            boundary_removed_by_split[
                "test"
            ],
        ),

        (
            "after_boundary_guard_total",
            len(provisional),
        ),
        (
            "after_boundary_guard_train",
            provisional_split_counts[
                "train"
            ],
        ),
        (
            "after_boundary_guard_val",
            provisional_split_counts[
                "val"
            ],
        ),
        (
            "after_boundary_guard_test",
            provisional_split_counts[
                "test"
            ],
        ),

        (
            "exact_duplicate_groups_total",
            len(
                exact_duplicate_groups
            ),
        ),
        (
            "exact_cross_split_duplicate_groups",
            len(
                exact_cross_split_groups
            ),
        ),
        (
            "exact_cross_split_duplicate_rows",
            len(
                exact_cross_split_ids
            ),
        ),

        (
            "canonical_duplicate_groups_total",
            len(
                canonical_duplicate_groups
            ),
        ),
        (
            "canonical_cross_split_groups",
            len(
                canonical_cross_split_groups
            ),
        ),
        (
            "canonical_cross_split_rows_removed",
            len(
                canonical_cross_split_ids
            ),
        ),
        (
            "additional_rows_due_to_RC_only",
            len(
                additional_rc_only_ids
            ),
        ),

        (
            "duplicate_guard_removed_from_train",
            duplicate_removed_by_split[
                "train"
            ],
        ),
        (
            "duplicate_guard_removed_from_val",
            duplicate_removed_by_split[
                "val"
            ],
        ),
        (
            "duplicate_guard_removed_from_test",
            duplicate_removed_by_split[
                "test"
            ],
        ),

        (
            "final_positive_total",
            final_total,
        ),
        (
            "final_train",
            final_split_counts[
                "train"
            ],
        ),
        (
            "final_val",
            final_split_counts[
                "val"
            ],
        ),
        (
            "final_test",
            final_split_counts[
                "test"
            ],
        ),

        (
            "final_train_plus",
            final_strand_counts[
                (
                    "train",
                    "+",
                )
            ],
        ),
        (
            "final_train_minus",
            final_strand_counts[
                (
                    "train",
                    "-",
                )
            ],
        ),
        (
            "final_val_plus",
            final_strand_counts[
                (
                    "val",
                    "+",
                )
            ],
        ),
        (
            "final_val_minus",
            final_strand_counts[
                (
                    "val",
                    "-",
                )
            ],
        ),
        (
            "final_test_plus",
            final_strand_counts[
                (
                    "test",
                    "+",
                )
            ],
        ),
        (
            "final_test_minus",
            final_strand_counts[
                (
                    "test",
                    "-",
                )
            ],
        ),

        (
            "final_exact_cross_split_overlap",
            final_exact_overlap,
        ),
        (
            "final_exact_or_RC_cross_split_overlap",
            final_canonical_overlap,
        ),
    ]


    with summary_tmp.open(
        "w",
        newline="",
    ) as handle:

        writer = csv.writer(
            handle,
            delimiter="\t",
            lineterminator="\n",
        )

        writer.writerow(
            [
                "metric",
                "value",
            ]
        )

        writer.writerows(
            summary
        )


    block_tmp.replace(
        BLOCK_FILE
    )

    out_tmp.replace(
        OUT_FILE
    )

    summary_tmp.replace(
        SUMMARY_FILE
    )


    print(
        "===== Boundary guard ====="
    )

    print(
        "Input eligible positives:",
        input_n,
    )

    print(
        "Origin-wrapping windows:",
        origin_wrapping_windows,
    )

    print(
        "Windows crossing block boundary:",
        cross_block_windows,
    )

    print(
        "Cross-block but same split kept:",
        cross_block_same_split,
    )

    print(
        "Cross-split windows removed:",
        cross_split_removed,
    )

    print()


    print(
        "===== Duplicate / leakage guard ====="
    )

    print(
        "Exact duplicate groups:",
        len(
            exact_duplicate_groups
        ),
    )

    print(
        "Exact cross-split groups:",
        len(
            exact_cross_split_groups
        ),
    )

    print(
        "Canonical exact/RC duplicate groups:",
        len(
            canonical_duplicate_groups
        ),
    )

    print(
        "Canonical cross-split rows removed:",
        len(
            canonical_cross_split_ids
        ),
    )

    print(
        "Additional rows due to RC only:",
        len(
            additional_rc_only_ids
        ),
    )

    print()


    print(
        "===== Final split ====="
    )

    print(
        "Final positives:",
        final_total,
    )

    print(
        "Train:",
        final_split_counts[
            "train"
        ],
    )

    print(
        "Validation:",
        final_split_counts[
            "val"
        ],
    )

    print(
        "Test:",
        final_split_counts[
            "test"
        ],
    )

    print(
        "Final exact cross-split overlap:",
        final_exact_overlap,
    )

    print(
        "Final exact/RC cross-split overlap:",
        final_canonical_overlap,
    )

    print()


    print(
        "Output:",
        OUT_FILE,
    )

    print(
        "Block assignment:",
        BLOCK_FILE,
    )

    print(
        "Summary:",
        SUMMARY_FILE,
    )

    print()

    print(
        "STEP 13 PASS"
    )


if __name__ == "__main__":
    main()
