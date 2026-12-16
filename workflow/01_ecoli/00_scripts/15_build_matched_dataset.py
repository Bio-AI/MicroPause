#!/usr/bin/env python
# Required Conda environment: ruiyan
#SBATCH --job-name=ecoli_matched_dataset
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=workflow/01_ecoli/00_logs/15_build_matched_dataset_%j.log
#SBATCH --open-mode=truncate

import sys
sys.dont_write_bytecode = True

import csv
import gzip
import random
from collections import Counter, defaultdict, deque
from pathlib import Path


ROOT = (Path(__file__).resolve().parents[2] / '01_ecoli')

POSITIVE_FILE = (
    ROOT
    / "11_block_split"
    / "Ecoli_4profile_support_ge2.split_positive_201bp.tsv.gz"
)

EDGE_FILE = (
    ROOT
    / "12_negative_candidates"
    / "Ecoli_4profile_support_ge2.negative_candidate_edges.tsv.gz"
)

REF = (
    ROOT
    / "00_reference"
    / "Ecoli_MG1655_NC_000913.3.fa"
)

OUT_DIR = (
    ROOT
    / "13_matched_dataset"
)

PAIR_FILE = (
    OUT_DIR
    / "Ecoli_4profile_support_ge2.matched_pairs.tsv.gz"
)

DATASET_FILE = (
    OUT_DIR
    / "Ecoli_4profile_support_ge2.CNN_dataset.tsv.gz"
)

SUMMARY_FILE = (
    OUT_DIR
    / "matched_dataset_summary.tsv"
)


CHROM = "NC_000913.3"
GENOME_LENGTH = 4_641_652

SEED = 1
HALF_WINDOW = 100

MAX_RESOLUTION_ROUNDS = 20


OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

sys.setrecursionlimit(
    300000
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


def circular_position(pos):

    return (
        (pos - 1)
        % GENOME_LENGTH
    ) + 1


def load_genome(path):

    parts = []

    with path.open() as handle:

        for line in handle:

            line = line.strip()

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

    if len(genome) != GENOME_LENGTH:

        raise RuntimeError(
            "Genome length mismatch: "
            f"{len(genome)} != {GENOME_LENGTH}"
        )

    bad = (
        set(genome)
        - set("ACGTN")
    )

    if bad:

        raise RuntimeError(
            f"Unexpected reference bases: "
            f"{sorted(bad)}"
        )

    if "N" in genome:

        raise RuntimeError(
            "Reference genome contains N"
        )

    return genome


def extract_201bp(
    genome,
    center,
    strand,
):

    bases = []

    for offset in range(
        -HALF_WINDOW,
        HALF_WINDOW + 1,
    ):

        pos = circular_position(
            center + offset
        )

        bases.append(
            genome[
                pos - 1
            ]
        )

    raw = "".join(
        bases
    )

    if strand == "+":

        seq = raw

    elif strand == "-":

        seq = (
            reverse_complement(
                raw
            )
        )

    else:

        raise RuntimeError(
            f"Invalid strand: {strand}"
        )

    if len(seq) != 201:

        raise RuntimeError(
            "Sequence length != 201 "
            f"at {center} {strand}"
        )

    if "N" in seq:

        raise RuntimeError(
            "Sequence contains N "
            f"at {center} {strand}"
        )

    return seq


def load_positives(path):

    records = {}

    with gzip.open(
        path,
        "rt",
    ) as handle:

        reader = csv.DictReader(
            handle,
            delimiter="\t",
        )

        if reader.fieldnames is None:

            raise RuntimeError(
                "Positive file has no header"
            )

        required = {
            "chrom",
            "position_1based",
            "strand",
            "support",
            "sequence_201bp",
            "split",
        }

        missing = (
            required
            - set(
                reader.fieldnames
            )
        )

        if missing:

            raise RuntimeError(
                "Missing positive columns: "
                f"{sorted(missing)}"
            )

        for row in reader:

            if row["chrom"] != CHROM:

                raise RuntimeError(
                    "Unexpected chromosome: "
                    f"{row['chrom']}"
                )

            pos = int(
                row[
                    "position_1based"
                ]
            )

            strand = row[
                "strand"
            ]

            split = row[
                "split"
            ]

            support = int(
                row[
                    "support"
                ]
            )

            sequence = (
                row[
                    "sequence_201bp"
                ]
                .upper()
            )

            if strand not in {
                "+",
                "-",
            }:

                raise RuntimeError(
                    f"Invalid positive strand: "
                    f"{strand}"
                )

            if split not in {
                "train",
                "val",
                "test",
            }:

                raise RuntimeError(
                    f"Invalid split: {split}"
                )

            if support not in {
                2,
                3,
                4,
            }:

                raise RuntimeError(
                    f"Invalid support: {support}"
                )

            if len(sequence) != 201:

                raise RuntimeError(
                    "Positive sequence "
                    "length != 201"
                )

            if not (
                set(sequence)
                <= set("ACGT")
            ):

                raise RuntimeError(
                    "Positive sequence "
                    "contains non-ACGT"
                )

            positive_id = (
                f"{CHROM}:{pos}:{strand}"
            )

            if positive_id in records:

                raise RuntimeError(
                    "Duplicate positive ID: "
                    f"{positive_id}"
                )

            row[
                "sequence_201bp"
            ] = sequence

            records[
                positive_id
            ] = row

    if not records:

        raise RuntimeError(
            "No positives loaded"
        )

    return records


def load_edges(
    path,
    positives,
):

    adjacency = defaultdict(
        list
    )

    metadata = {}

    edge_n = 0

    with gzip.open(
        path,
        "rt",
    ) as handle:

        reader = csv.DictReader(
            handle,
            delimiter="\t",
        )

        if reader.fieldnames is None:

            raise RuntimeError(
                "Candidate edge file "
                "has no header"
            )

        required = {
            "positive_id",
            "positive_position_1based",
            "strand",
            "split",
            "positive_support",
            "supporter_profiles",
            "direction",
            "distance",
            "negative_position_1based",
            "negative_center_block",
            "negative_window_blocks",
        }

        missing = (
            required
            - set(
                reader.fieldnames
            )
        )

        if missing:

            raise RuntimeError(
                "Missing edge columns: "
                f"{sorted(missing)}"
            )

        for row in reader:

            edge_n += 1

            positive_id = (
                row[
                    "positive_id"
                ]
            )

            if positive_id not in positives:

                raise RuntimeError(
                    "Edge references unknown "
                    f"positive: {positive_id}"
                )

            positive = (
                positives[
                    positive_id
                ]
            )

            strand = row[
                "strand"
            ]

            split = row[
                "split"
            ]

            positive_pos = int(
                row[
                    "positive_position_1based"
                ]
            )

            negative_pos = int(
                row[
                    "negative_position_1based"
                ]
            )

            distance = int(
                row[
                    "distance"
                ]
            )

            direction = row[
                "direction"
            ]

            positive_support = int(
                row[
                    "positive_support"
                ]
            )

            if strand != positive[
                "strand"
            ]:

                raise RuntimeError(
                    "Edge/positive strand mismatch: "
                    f"{positive_id}"
                )

            if split != positive[
                "split"
            ]:

                raise RuntimeError(
                    "Edge/positive split mismatch: "
                    f"{positive_id}"
                )

            if (
                positive_pos
                != int(
                    positive[
                        "position_1based"
                    ]
                )
            ):

                raise RuntimeError(
                    "Edge/positive coordinate "
                    f"mismatch: {positive_id}"
                )

            if (
                positive_support
                != int(
                    positive[
                        "support"
                    ]
                )
            ):

                raise RuntimeError(
                    "Edge/positive support "
                    f"mismatch: {positive_id}"
                )

            if not (
                300
                <= distance
                <= 320
            ):

                raise RuntimeError(
                    "Invalid negative distance: "
                    f"{distance}"
                )

            if direction not in {
                "upstream",
                "downstream",
            }:

                raise RuntimeError(
                    "Invalid direction: "
                    f"{direction}"
                )

            candidate = (
                strand,
                negative_pos,
            )

            key = (
                positive_id,
                candidate,
            )

            if key in metadata:

                raise RuntimeError(
                    "Duplicate candidate edge: "
                    f"{key}"
                )

            adjacency[
                positive_id
            ].append(
                candidate
            )

            metadata[
                key
            ] = {
                "split":
                    split,

                "direction":
                    direction,

                "distance":
                    distance,

                "negative_center_block":
                    row[
                        "negative_center_block"
                    ],

                "negative_window_blocks":
                    row[
                        "negative_window_blocks"
                    ],

                "positive_support":
                    positive_support,

                "supporter_profiles":
                    row[
                        "supporter_profiles"
                    ],
            }

    if edge_n == 0:

        raise RuntimeError(
            "No candidate edges loaded"
        )

    return (
        adjacency,
        metadata,
        edge_n,
    )


def maximum_matching(
    adjacency,
    positive_ids,
    seed,
):

    rng = random.Random(
        seed
    )

    left_nodes = sorted(
        positive_ids
    )

    rng.shuffle(
        left_nodes
    )

    neighbors = {}

    for positive_id in left_nodes:

        values = sorted(
            set(
                adjacency.get(
                    positive_id,
                    []
                )
            ),
            key=lambda x: (
                x[0],
                x[1],
            ),
        )

        rng.shuffle(
            values
        )

        neighbors[
            positive_id
        ] = values


    pair_u = {
        positive_id: None
        for positive_id
        in left_nodes
    }

    pair_v = {}

    dist = {}

    INF = 10**18


    def bfs():

        queue = deque()

        found_free = False

        for positive_id in left_nodes:

            if (
                pair_u[
                    positive_id
                ]
                is None
            ):

                dist[
                    positive_id
                ] = 0

                queue.append(
                    positive_id
                )

            else:

                dist[
                    positive_id
                ] = INF


        while queue:

            positive_id = (
                queue.popleft()
            )

            for candidate in (
                neighbors[
                    positive_id
                ]
            ):

                other_positive = (
                    pair_v.get(
                        candidate
                    )
                )

                if other_positive is None:

                    found_free = True

                elif (
                    dist.get(
                        other_positive,
                        INF,
                    )
                    == INF
                ):

                    dist[
                        other_positive
                    ] = (
                        dist[
                            positive_id
                        ]
                        + 1
                    )

                    queue.append(
                        other_positive
                    )

        return found_free


    def dfs(
        positive_id,
    ):

        for candidate in (
            neighbors[
                positive_id
            ]
        ):

            other_positive = (
                pair_v.get(
                    candidate
                )
            )

            if (
                other_positive is None
                or
                (
                    dist.get(
                        other_positive,
                        INF,
                    )
                    ==
                    dist[
                        positive_id
                    ]
                    + 1
                    and
                    dfs(
                        other_positive
                    )
                )
            ):

                pair_u[
                    positive_id
                ] = candidate

                pair_v[
                    candidate
                ] = positive_id

                return True

        dist[
            positive_id
        ] = INF

        return False


    while bfs():

        for positive_id in left_nodes:

            if (
                pair_u[
                    positive_id
                ]
                is None
            ):

                dfs(
                    positive_id
                )


    return pair_u


def main():

    print(
        "============================================================"
    )
    print(
        "05_zanting - E. coli"
    )
    print(
        "Step 15: build final matched "
        "positive-negative dataset"
    )
    print(
        "============================================================"
    )


    genome = load_genome(
        REF
    )

    positives = (
        load_positives(
            POSITIVE_FILE
        )
    )

    (
        adjacency,
        edge_metadata,
        edge_n,
    ) = load_edges(
        EDGE_FILE,
        positives,
    )


    print(
        "Positive samples:",
        len(
            positives
        ),
    )

    print(
        "Candidate edges:",
        edge_n,
    )

    print(
        "Positive nodes with >=1 candidate:",
        len(
            adjacency
        ),
    )


    groups = defaultdict(
        list
    )

    for (
        positive_id,
        row,
    ) in positives.items():

        group = (
            row[
                "split"
            ],
            row[
                "strand"
            ],
        )

        groups[
            group
        ].append(
            positive_id
        )


    group_order = [
        ("train", "+"),
        ("train", "-"),
        ("val", "+"),
        ("val", "-"),
        ("test", "+"),
        ("test", "-"),
    ]


    # Fixed positive canonical sequences.
    # Step 13 should already ensure no
    # cross-split positive leakage.

    positive_canonical_splits = defaultdict(
        set
    )

    for row in positives.values():

        canonical = (
            canonical_sequence(
                row[
                    "sequence_201bp"
                ]
            )
        )

        positive_canonical_splits[
            canonical
        ].add(
            row[
                "split"
            ]
        )


    positive_cross_split_canonical = {
        canonical
        for (
            canonical,
            splits,
        )
        in positive_canonical_splits.items()
        if len(splits) > 1
    }


    if positive_cross_split_canonical:

        raise RuntimeError(
            "Positive canonical "
            "cross-split leakage remains "
            "before matching"
        )


    candidate_canonical_cache = {}


    def candidate_canonical(
        candidate,
    ):

        if (
            candidate
            not in
            candidate_canonical_cache
        ):

            (
                strand,
                position,
            ) = candidate

            sequence = (
                extract_201bp(
                    genome,
                    position,
                    strand,
                )
            )

            candidate_canonical_cache[
                candidate
            ] = (
                canonical_sequence(
                    sequence
                )
            )

        return (
            candidate_canonical_cache[
                candidate
            ]
        )


    print()

    print(
        "============================================================"
    )
    print(
        "Maximum 1:1 matching "
        "+ canonical leakage resolution"
    )
    print(
        "============================================================"
    )


    banned_cross_split_canonical = set()

    matching_iteration = 0

    initial_cross_split_canonical_conflicts = None

    baseline_maximum_matching = None


    while True:

        matching_iteration += 1

        matched = {}

        group_counts = {}


        for (
            group_index,
            group,
        ) in enumerate(
            group_order
        ):

            (
                split,
                strand,
            ) = group

            positive_ids = (
                groups[
                    group
                ]
            )


            filtered_adjacency = {
                positive_id: [
                    candidate
                    for candidate
                    in adjacency.get(
                        positive_id,
                        [],
                    )
                    if (
                        candidate_canonical(
                            candidate
                        )
                        not in
                        banned_cross_split_canonical
                    )
                ]
                for positive_id
                in positive_ids
            }


            pair_u = (
                maximum_matching(
                    filtered_adjacency,
                    positive_ids,
                    SEED
                    + group_index,
                )
            )


            matched_group = {
                positive_id:
                    candidate
                for (
                    positive_id,
                    candidate,
                )
                in pair_u.items()
                if candidate is not None
            }


            matched.update(
                matched_group
            )


            group_counts[
                group
            ] = {
                "positive_total":
                    len(
                        positive_ids
                    ),

                "matched":
                    len(
                        matched_group
                    ),

                "unmatched":
                    len(
                        positive_ids
                    )
                    - len(
                        matched_group
                    ),
            }


        if (
            baseline_maximum_matching
            is None
        ):

            baseline_maximum_matching = (
                len(
                    matched
                )
            )


        combined_canonical_splits = defaultdict(
            set
        )

        for (
            canonical,
            splits,
        ) in (
            positive_canonical_splits.items()
        ):

            combined_canonical_splits[
                canonical
            ].update(
                splits
            )


        selected_negative_canonical = set()


        for (
            positive_id,
            candidate,
        ) in matched.items():

            split = (
                positives[
                    positive_id
                ][
                    "split"
                ]
            )

            canonical = (
                candidate_canonical(
                    candidate
                )
            )

            selected_negative_canonical.add(
                canonical
            )

            combined_canonical_splits[
                canonical
            ].add(
                split
            )


        conflicts = {
            canonical
            for canonical
            in selected_negative_canonical
            if (
                len(
                    combined_canonical_splits[
                        canonical
                    ]
                )
                > 1
            )
        }


        if (
            initial_cross_split_canonical_conflicts
            is None
        ):

            initial_cross_split_canonical_conflicts = (
                len(
                    conflicts
                )
            )


        print(
            "iteration",
            matching_iteration,
            "matched=",
            len(
                matched
            ),
            "cross_split_canonical_conflicts=",
            len(
                conflicts
            ),
            "banned_total=",
            len(
                banned_cross_split_canonical
            ),
        )


        if not conflicts:

            break


        old_n = len(
            banned_cross_split_canonical
        )

        banned_cross_split_canonical.update(
            conflicts
        )


        if (
            len(
                banned_cross_split_canonical
            )
            == old_n
        ):

            raise RuntimeError(
                "Canonical leakage resolution "
                "made no progress"
            )


        if (
            matching_iteration
            >= MAX_RESOLUTION_ROUNDS
        ):

            raise RuntimeError(
                "Exceeded maximum canonical "
                "leakage-resolution rounds"
            )


    resolution_rounds = (
        matching_iteration
        - 1
    )

    final_matches = len(
        matched
    )

    pairs_lost_to_leakage_guard = (
        baseline_maximum_matching
        - final_matches
    )


    if (
        pairs_lost_to_leakage_guard
        < 0
    ):

        raise RuntimeError(
            "Final matching exceeds "
            "baseline maximum matching"
        )


    print()

    print(
        "============================================================"
    )
    print(
        "Final maximum matching"
    )
    print(
        "============================================================"
    )


    for group in group_order:

        info = (
            group_counts[
                group
            ]
        )

        print()

        print(
            group[0],
            group[1],
        )

        print(
            "  positives:",
            info[
                "positive_total"
            ],
        )

        print(
            "  matched:",
            info[
                "matched"
            ],
        )

        print(
            "  unmatched:",
            info[
                "unmatched"
            ],
        )


    print()

    print(
        "Baseline maximum matching:",
        baseline_maximum_matching,
    )

    print(
        "Final leakage-free matching:",
        final_matches,
    )

    print(
        "Pairs lost to leakage guard:",
        pairs_lost_to_leakage_guard,
    )


    all_positive_sequences = {
        row[
            "sequence_201bp"
        ]
        for row
        in positives.values()
    }


    pairs = []

    negative_sequences = set()
    negative_centers = set()

    direction_counts = Counter()
    distance_counts = Counter()
    split_pair_counts = Counter()
    strand_pair_counts = Counter()
    support_pair_counts = Counter()


    for (
        positive_id,
        candidate,
    ) in matched.items():

        positive = (
            positives[
                positive_id
            ]
        )

        (
            strand,
            negative_pos,
        ) = candidate

        positive_pos = int(
            positive[
                "position_1based"
            ]
        )

        split = (
            positive[
                "split"
            ]
        )

        support = int(
            positive[
                "support"
            ]
        )


        if (
            positive[
                "strand"
            ]
            != strand
        ):

            raise RuntimeError(
                "Pair strand mismatch: "
                f"{positive_id}"
            )


        meta = (
            edge_metadata[
                (
                    positive_id,
                    candidate,
                )
            ]
        )


        if (
            meta[
                "split"
            ]
            != split
        ):

            raise RuntimeError(
                "Pair split mismatch: "
                f"{positive_id}"
            )


        direction = (
            meta[
                "direction"
            ]
        )

        distance = int(
            meta[
                "distance"
            ]
        )


        negative_sequence = (
            extract_201bp(
                genome,
                negative_pos,
                strand,
            )
        )

        positive_sequence = (
            positive[
                "sequence_201bp"
            ]
        )


        if (
            negative_sequence
            in all_positive_sequences
        ):

            raise RuntimeError(
                "Negative sequence "
                "exactly matches a "
                "positive sequence"
            )


        negative_center_key = (
            strand,
            negative_pos,
        )


        if (
            negative_center_key
            in negative_centers
        ):

            raise RuntimeError(
                "Negative center reused: "
                f"{negative_center_key}"
            )


        negative_centers.add(
            negative_center_key
        )

        negative_sequences.add(
            negative_sequence
        )


        pairs.append(
            {
                "positive_id":
                    positive_id,

                "split":
                    split,

                "strand":
                    strand,

                "positive_support":
                    support,

                "supporter_profiles":
                    meta[
                        "supporter_profiles"
                    ],

                "positive_position_1based":
                    positive_pos,

                "negative_position_1based":
                    negative_pos,

                "direction":
                    direction,

                "distance":
                    distance,

                "negative_center_block":
                    meta[
                        "negative_center_block"
                    ],

                "negative_window_blocks":
                    meta[
                        "negative_window_blocks"
                    ],

                "positive_sequence_201bp":
                    positive_sequence,

                "negative_sequence_201bp":
                    negative_sequence,
            }
        )


        direction_counts[
            direction
        ] += 1

        distance_counts[
            distance
        ] += 1

        split_pair_counts[
            split
        ] += 1

        strand_pair_counts[
            strand
        ] += 1

        support_pair_counts[
            support
        ] += 1


    if len(pairs) != final_matches:

        raise RuntimeError(
            "Final pair count does not "
            "match final matching"
        )


    if (
        len(
            negative_centers
        )
        != len(
            pairs
        )
    ):

        raise RuntimeError(
            "Negative-center uniqueness "
            "check failed"
        )


    split_rank = {
        "train": 0,
        "val": 1,
        "test": 2,
    }


    pairs.sort(
        key=lambda record: (
            split_rank[
                record[
                    "split"
                ]
            ],
            record[
                "strand"
            ],
            record[
                "positive_position_1based"
            ],
        )
    )


    # ========================================================
    # Final leakage audit
    # ========================================================

    sequence_sets = {
        "train": set(),
        "val": set(),
        "test": set(),
    }

    canonical_sets = {
        "train": set(),
        "val": set(),
        "test": set(),
    }


    for pair in pairs:

        split = (
            pair[
                "split"
            ]
        )

        for sequence in [
            pair[
                "positive_sequence_201bp"
            ],
            pair[
                "negative_sequence_201bp"
            ],
        ]:

            sequence_sets[
                split
            ].add(
                sequence
            )

            canonical_sets[
                split
            ].add(
                canonical_sequence(
                    sequence
                )
            )


    exact_train_val = len(
        sequence_sets[
            "train"
        ]
        &
        sequence_sets[
            "val"
        ]
    )

    exact_train_test = len(
        sequence_sets[
            "train"
        ]
        &
        sequence_sets[
            "test"
        ]
    )

    exact_val_test = len(
        sequence_sets[
            "val"
        ]
        &
        sequence_sets[
            "test"
        ]
    )


    canonical_train_val = len(
        canonical_sets[
            "train"
        ]
        &
        canonical_sets[
            "val"
        ]
    )

    canonical_train_test = len(
        canonical_sets[
            "train"
        ]
        &
        canonical_sets[
            "test"
        ]
    )

    canonical_val_test = len(
        canonical_sets[
            "val"
        ]
        &
        canonical_sets[
            "test"
        ]
    )


    if any(
        [
            exact_train_val,
            exact_train_test,
            exact_val_test,
            canonical_train_val,
            canonical_train_test,
            canonical_val_test,
        ]
    ):

        raise RuntimeError(
            "Final cross-split sequence "
            "leakage detected"
        )


    positive_negative_exact_overlap = len(
        all_positive_sequences
        &
        negative_sequences
    )


    if (
        positive_negative_exact_overlap
        != 0
    ):

        raise RuntimeError(
            "Positive-negative exact "
            "sequence overlap detected"
        )


    # ========================================================
    # Write outputs only after all checks pass
    # ========================================================

    pair_tmp = Path(
        str(
            PAIR_FILE
        )
        + ".tmp"
    )

    dataset_tmp = Path(
        str(
            DATASET_FILE
        )
        + ".tmp"
    )

    summary_tmp = Path(
        str(
            SUMMARY_FILE
        )
        + ".tmp"
    )


    with gzip.open(
        pair_tmp,
        "wt",
    ) as handle:

        fields = [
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
        ]


        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            delimiter="\t",
            lineterminator="\n",
        )

        writer.writeheader()


        for (
            pair_index,
            pair,
        ) in enumerate(
            pairs,
            start=1,
        ):

            row = pair.copy()

            row[
                "pair_id"
            ] = (
                f"pair_{pair_index:06d}"
            )

            writer.writerow(
                row
            )


    with gzip.open(
        dataset_tmp,
        "wt",
    ) as handle:

        fields = [
            "pair_id",
            "split",
            "label",
            "class",
            "chrom",
            "position_1based",
            "strand",
            "sequence_201bp",
        ]


        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            delimiter="\t",
            lineterminator="\n",
        )

        writer.writeheader()


        for (
            pair_index,
            pair,
        ) in enumerate(
            pairs,
            start=1,
        ):

            pair_id = (
                f"pair_{pair_index:06d}"
            )


            writer.writerow(
                {
                    "pair_id":
                        pair_id,

                    "split":
                        pair[
                            "split"
                        ],

                    "label":
                        1,

                    "class":
                        "pause",

                    "chrom":
                        CHROM,

                    "position_1based":
                        pair[
                            "positive_position_1based"
                        ],

                    "strand":
                        pair[
                            "strand"
                        ],

                    "sequence_201bp":
                        pair[
                            "positive_sequence_201bp"
                        ],
                }
            )


            writer.writerow(
                {
                    "pair_id":
                        pair_id,

                    "split":
                        pair[
                            "split"
                        ],

                    "label":
                        0,

                    "class":
                        "nonpause",

                    "chrom":
                        CHROM,

                    "position_1based":
                        pair[
                            "negative_position_1based"
                        ],

                    "strand":
                        pair[
                            "strand"
                        ],

                    "sequence_201bp":
                        pair[
                            "negative_sequence_201bp"
                        ],
                }
            )


    summary = [
        (
            "seed",
            SEED,
        ),

        (
            "initial_cross_split_canonical_conflict_groups",
            initial_cross_split_canonical_conflicts,
        ),

        (
            "canonical_conflict_resolution_rounds",
            resolution_rounds,
        ),

        (
            "banned_cross_split_canonical_negative_groups",
            len(
                banned_cross_split_canonical
            ),
        ),

        (
            "baseline_maximum_matching",
            baseline_maximum_matching,
        ),

        (
            "final_leakage_free_matching",
            final_matches,
        ),

        (
            "pairs_lost_to_leakage_guard",
            pairs_lost_to_leakage_guard,
        ),

        (
            "original_positive_total",
            len(
                positives
            ),
        ),

        (
            "matched_pairs",
            len(
                pairs
            ),
        ),

        (
            "unmatched_positives",
            len(
                positives
            )
            - len(
                pairs
            ),
        ),

        (
            "final_dataset_rows",
            len(
                pairs
            )
            * 2,
        ),

        (
            "pause_rows",
            len(
                pairs
            ),
        ),

        (
            "nonpause_rows",
            len(
                pairs
            ),
        ),

        (
            "train_pairs",
            split_pair_counts[
                "train"
            ],
        ),

        (
            "val_pairs",
            split_pair_counts[
                "val"
            ],
        ),

        (
            "test_pairs",
            split_pair_counts[
                "test"
            ],
        ),

        (
            "plus_pairs",
            strand_pair_counts[
                "+"
            ],
        ),

        (
            "minus_pairs",
            strand_pair_counts[
                "-"
            ],
        ),

        (
            "support_2_pairs",
            support_pair_counts[
                2
            ],
        ),

        (
            "support_3_pairs",
            support_pair_counts[
                3
            ],
        ),

        (
            "support_4_pairs",
            support_pair_counts[
                4
            ],
        ),

        (
            "upstream_negatives",
            direction_counts[
                "upstream"
            ],
        ),

        (
            "downstream_negatives",
            direction_counts[
                "downstream"
            ],
        ),

        (
            "unique_negative_centers",
            len(
                negative_centers
            ),
        ),

        (
            "unique_negative_sequences",
            len(
                negative_sequences
            ),
        ),

        (
            "positive_negative_exact_sequence_overlap",
            positive_negative_exact_overlap,
        ),

        (
            "exact_sequence_overlap_train_val",
            exact_train_val,
        ),

        (
            "exact_sequence_overlap_train_test",
            exact_train_test,
        ),

        (
            "exact_sequence_overlap_val_test",
            exact_val_test,
        ),

        (
            "canonical_RC_overlap_train_val",
            canonical_train_val,
        ),

        (
            "canonical_RC_overlap_train_test",
            canonical_train_test,
        ),

        (
            "canonical_RC_overlap_val_test",
            canonical_val_test,
        ),
    ]


    for distance in range(
        300,
        321,
    ):

        summary.append(
            (
                f"negative_distance_{distance}",
                distance_counts[
                    distance
                ],
            )
        )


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


    pair_tmp.replace(
        PAIR_FILE
    )

    dataset_tmp.replace(
        DATASET_FILE
    )

    summary_tmp.replace(
        SUMMARY_FILE
    )


    print()

    print(
        "============================================================"
    )
    print(
        "Final matched positive-negative dataset"
    )
    print(
        "============================================================"
    )


    for (
        metric,
        value,
    ) in summary:

        if not metric.startswith(
            "negative_distance_"
        ):

            print(
                f"{metric}: {value}"
            )


    print()

    print(
        "Outputs:"
    )

    print(
        PAIR_FILE
    )

    print(
        DATASET_FILE
    )

    print(
        SUMMARY_FILE
    )

    print()

    print(
        "STEP 15 PASS"
    )


if __name__ == "__main__":
    main()
