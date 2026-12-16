#!/usr/bin/env python
# Required Conda environment: ruiyan
#SBATCH --job-name=ecoli_neg_candidates
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=workflow/01_ecoli/00_logs/14_build_negative_candidates_%j.log
#SBATCH --open-mode=truncate

import sys
sys.dont_write_bytecode = True

import csv
import gzip
import statistics
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np


ROOT = (Path(__file__).resolve().parents[2] / '01_ecoli')

POSITIVE_FILE = (
    ROOT
    / "11_block_split"
    / "Ecoli_4profile_support_ge2.split_positive_201bp.tsv.gz"
)

BLOCK_FILE = (
    ROOT
    / "11_block_split"
    / "block_assignments.tsv"
)

THREEPRIME_DIR = (
    ROOT
    / "06_3prime_ends"
)

PAUSE_DIR = (
    ROOT
    / "07_pause_calling"
)

REF = (
    ROOT
    / "00_reference"
    / "Ecoli_MG1655_NC_000913.3.fa"
)

ANN = (
    ROOT
    / "00_reference"
    / "annotation"
)

HARD_MASK_FILE = (
    ANN
    / "rRNA_tRNA_exclusion.bed"
)

SMALL_RNA_FILE = (
    ANN
    / "small_stable_RNA_3prime_exclusion.tsv"
)

TERMINATOR_FILE = (
    ANN
    / "Conway2014_intrinsic_terminators_NC_000913.3.tsv"
)

OUT_DIR = (
    ROOT
    / "12_negative_candidates"
)

EDGE_FILE = (
    OUT_DIR
    / "Ecoli_4profile_support_ge2.negative_candidate_edges.tsv.gz"
)

SUMMARY_FILE = (
    OUT_DIR
    / "negative_candidate_audit_summary.tsv"
)


SAMPLES = [
    "SRR24324338",
    "SRR24324339",
    "SRR24324340",
    "SRR1232430",
]

BAO_SAMPLES = [
    "SRR24324338",
    "SRR24324339",
    "SRR24324340",
]

LARSON_SAMPLE = "SRR1232430"


CHROM = "NC_000913.3"

GENOME_LENGTH = 4_641_652

BLOCK_SIZE = 50_000

TOTAL_BLOCKS = (
    GENOME_LENGTH
    + BLOCK_SIZE
    - 1
) // BLOCK_SIZE


SEQUENCE_HALF_WINDOW = 100

CALLER_LEFT = 100
CALLER_RIGHT = 99

MIN_NONZERO_BACKGROUND = 20

NEGATIVE_DISTANCE_MIN = 300
NEGATIVE_DISTANCE_MAX = 320


OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

sys.setrecursionlimit(
    200000
)


COMPLEMENT = str.maketrans(
    "ACGTNacgtn",
    "TGCANtgcan",
)


def reverse_complement(seq):

    return seq.translate(
        COMPLEMENT
    )[::-1]


def circular_position(pos):

    return (
        (pos - 1)
        % GENOME_LENGTH
    ) + 1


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


def touched_blocks_201(center):

    coordinates = [
        circular_position(
            center
            - SEQUENCE_HALF_WINDOW
        ),
        circular_position(
            center
        ),
        circular_position(
            center
            + SEQUENCE_HALF_WINDOW
        ),
    ]

    return sorted(
        {
            block_of_position(pos)
            for pos
            in coordinates
        }
    )


def load_genome(path):

    if not path.is_file():

        raise RuntimeError(
            f"Missing reference: {path}"
        )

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
        - set("ACGTN")
    )

    if bad:

        raise RuntimeError(
            f"Unexpected reference bases: "
            f"{sorted(bad)}"
        )

    return genome


def extract_201bp(
    genome,
    center,
    strand,
):

    center0 = (
        center - 1
    )

    indices = [
        (
            center0 + offset
        )
        % GENOME_LENGTH
        for offset
        in range(
            -SEQUENCE_HALF_WINDOW,
            SEQUENCE_HALF_WINDOW + 1,
        )
    ]

    raw = "".join(
        genome[index]
        for index
        in indices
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
            "Extracted sequence "
            "is not 201 bp"
        )

    return sequence


def load_block_assignment(path):

    if not path.is_file():

        raise RuntimeError(
            f"Missing block assignment: "
            f"{path}"
        )

    assignment = {}

    with path.open() as handle:

        reader = csv.DictReader(
            handle,
            delimiter="\t",
        )

        required = {
            "block_id",
            "start_1based",
            "end_1based",
            "split",
        }

        if reader.fieldnames is None:

            raise RuntimeError(
                "Block file has no header"
            )

        missing = (
            required
            - set(
                reader.fieldnames
            )
        )

        if missing:

            raise RuntimeError(
                "Missing block columns: "
                f"{sorted(missing)}"
            )

        for row in reader:

            block = int(
                row[
                    "block_id"
                ]
            )

            split = row[
                "split"
            ]

            if split not in {
                "train",
                "val",
                "test",
            }:

                raise RuntimeError(
                    f"Invalid split: {split}"
                )

            if block in assignment:

                raise RuntimeError(
                    f"Duplicate block: {block}"
                )

            assignment[
                block
            ] = split

    expected_blocks = set(
        range(
            1,
            TOTAL_BLOCKS + 1,
        )
    )

    if (
        set(assignment)
        != expected_blocks
    ):

        raise RuntimeError(
            "Block assignment does not "
            "cover the complete genome"
        )

    return assignment


def load_hard_mask(path):

    mask = np.zeros(
        GENOME_LENGTH,
        dtype=bool,
    )

    intervals = 0

    with path.open() as handle:

        for line in handle:

            if not line.strip():
                continue

            fields = (
                line.rstrip("\n")
                .split("\t")
            )

            if len(fields) < 3:

                raise RuntimeError(
                    "Invalid rRNA/tRNA BED line"
                )

            chrom = fields[0]

            start0 = int(
                fields[1]
            )

            end0 = int(
                fields[2]
            )

            if chrom != CHROM:

                raise RuntimeError(
                    "Unexpected chromosome "
                    "in rRNA/tRNA BED: "
                    f"{chrom}"
                )

            if not (
                0 <= start0
                < end0
                <= GENOME_LENGTH
            ):

                raise RuntimeError(
                    "Invalid rRNA/tRNA interval: "
                    f"{start0}-{end0}"
                )

            mask[
                start0:end0
            ] = True

            intervals += 1

    if intervals == 0:

        raise RuntimeError(
            "No rRNA/tRNA intervals loaded"
        )

    return (
        mask,
        intervals,
    )


def load_small_rna_ends(path):

    ends = set()

    with path.open() as handle:

        reader = csv.DictReader(
            handle,
            delimiter="\t",
        )

        if reader.fieldnames is None:

            raise RuntimeError(
                "Small-RNA file has no header"
            )

        required = {
            "position_1based",
            "strand",
        }

        missing = (
            required
            - set(
                reader.fieldnames
            )
        )

        if missing:

            raise RuntimeError(
                "Missing small-RNA columns: "
                f"{sorted(missing)}"
            )

        for row in reader:

            pos = int(
                row[
                    "position_1based"
                ]
            )

            strand = row[
                "strand"
            ]

            if strand not in {
                "+",
                "-",
            }:

                raise RuntimeError(
                    f"Invalid small-RNA strand: "
                    f"{strand}"
                )

            ends.add(
                (
                    pos,
                    strand,
                )
            )

    if not ends:

        raise RuntimeError(
            "No small/stable RNA ends loaded"
        )

    return ends


def load_terminator_markers(path):

    markers = {
        "+": np.zeros(
            GENOME_LENGTH,
            dtype=bool,
        ),
        "-": np.zeros(
            GENOME_LENGTH,
            dtype=bool,
        ),
    }

    seen = set()

    with path.open() as handle:

        reader = csv.DictReader(
            handle,
            delimiter="\t",
        )

        if reader.fieldnames is None:

            raise RuntimeError(
                "Intrinsic TES file "
                "has no header"
            )

        required = {
            "chrom",
            "position_1based",
            "strand",
        }

        missing = (
            required
            - set(
                reader.fieldnames
            )
        )

        if missing:

            raise RuntimeError(
                "Missing TES columns: "
                f"{sorted(missing)}"
            )

        for row in reader:

            if row["chrom"] != CHROM:

                raise RuntimeError(
                    "Unexpected chromosome "
                    "in TES file: "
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

            if not (
                1 <= pos
                <= GENOME_LENGTH
            ):

                raise RuntimeError(
                    f"Invalid TES coordinate: "
                    f"{pos}"
                )

            if strand not in {
                "+",
                "-",
            }:

                raise RuntimeError(
                    f"Invalid TES strand: "
                    f"{strand}"
                )

            key = (
                pos,
                strand,
            )

            if key in seen:

                raise RuntimeError(
                    f"Duplicate TES: {key}"
                )

            seen.add(
                key
            )

            markers[
                strand
            ][
                pos - 1
            ] = True

    if not seen:

        raise RuntimeError(
            "No intrinsic TES loaded"
        )

    return (
        markers,
        len(seen),
    )


def circular_window_sum(
    x,
    left,
    right,
):

    x_int = x.astype(
        np.int32,
        copy=False,
    )

    extended = np.concatenate(
        (
            x_int[
                -left:
            ],
            x_int,
            x_int[
                :right
            ],
        )
    )

    window_length = (
        left
        + right
        + 1
    )

    prefix = np.empty(
        len(extended) + 1,
        dtype=np.int64,
    )

    prefix[0] = 0

    np.cumsum(
        extended,
        out=prefix[1:],
    )

    return (
        prefix[
            window_length:
            window_length
            + GENOME_LENGTH
        ]
        -
        prefix[
            :GENOME_LENGTH
        ]
    )


def load_detectable_positions(
    sample,
    hard_mask,
):

    arrays = {
        "+": np.zeros(
            GENOME_LENGTH,
            dtype=bool,
        ),
        "-": np.zeros(
            GENOME_LENGTH,
            dtype=bool,
        ),
    }

    path = (
        THREEPRIME_DIR
        / f"{sample}.3prime_counts.tsv.gz"
    )

    if not path.is_file():

        raise RuntimeError(
            f"Missing 3prime file: {path}"
        )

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
                f"{sample}: 3prime file "
                "has no header"
            )

        required = {
            "position_1based",
            "transcription_strand",
        }

        missing = (
            required
            - set(
                reader.fieldnames
            )
        )

        if missing:

            raise RuntimeError(
                f"{sample}: missing "
                f"3prime columns "
                f"{sorted(missing)}"
            )

        for row in reader:

            pos = int(
                row[
                    "position_1based"
                ]
            )

            strand = row[
                "transcription_strand"
            ]

            if strand not in {
                "+",
                "-",
            }:

                raise RuntimeError(
                    f"{sample}: invalid "
                    f"transcription strand "
                    f"{strand}"
                )

            arrays[
                strand
            ][
                pos - 1
            ] = True


    detectable = {}

    for strand in [
        "+",
        "-",
    ]:

        x = arrays[
            strand
        ].copy()

        # Same rRNA/tRNA hard mask used by pause caller.
        x[
            hard_mask
        ] = False

        background_n = (
            circular_window_sum(
                x,
                CALLER_LEFT,
                CALLER_RIGHT,
            )
        )

        detectable[
            strand
        ] = (
            x
            &
            (
                background_n
                >
                MIN_NONZERO_BACKGROUND
            )
        )

    return detectable


def load_pause_union():

    union = {
        "+": np.zeros(
            GENOME_LENGTH,
            dtype=bool,
        ),
        "-": np.zeros(
            GENOME_LENGTH,
            dtype=bool,
        ),
    }

    per_sample = {}

    for sample in SAMPLES:

        path = (
            PAUSE_DIR
            / f"{sample}.pauses.tsv.gz"
        )

        if not path.is_file():

            raise RuntimeError(
                f"Missing pause file: {path}"
            )

        n = 0

        with gzip.open(
            path,
            "rt",
        ) as handle:

            reader = csv.DictReader(
                handle,
                delimiter="\t",
            )

            for row in reader:

                pos = int(
                    row[
                        "position_1based"
                    ]
                )

                strand = row[
                    "strand"
                ]

                union[
                    strand
                ][
                    pos - 1
                ] = True

                n += 1

        per_sample[
            sample
        ] = n

    return (
        union,
        per_sample,
    )


def load_positives(path):

    rows = []

    sequences = set()

    seen_ids = set()

    support_distribution = Counter()

    required_present = {
        sample:
            f"{sample}_present"
        for sample
        in SAMPLES
    }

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
            "bao_support",
            "larson_present",
            "sequence_201bp",
            "split",
            *required_present.values(),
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
                    "Unexpected positive chromosome: "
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
                    f"Invalid positive split: "
                    f"{split}"
                )


            if support not in {
                2,
                3,
                4,
            }:

                raise RuntimeError(
                    f"Invalid support: "
                    f"{support}"
                )


            if (
                len(sequence)
                != 201
            ):

                raise RuntimeError(
                    "Positive sequence "
                    "is not 201 bp"
                )


            if not (
                set(sequence)
                <= set("ACGT")
            ):

                raise RuntimeError(
                    "Positive sequence "
                    "contains non-ACGT bases"
                )


            supporters = tuple(
                sample
                for sample
                in SAMPLES
                if int(
                    row[
                        required_present[
                            sample
                        ]
                    ]
                )
                == 1
            )


            if (
                len(supporters)
                != support
            ):

                raise RuntimeError(
                    "Support count does not "
                    "match *_present columns "
                    f"at {pos} {strand}"
                )


            bao_support = int(
                row[
                    "bao_support"
                ]
            )

            observed_bao = sum(
                sample in supporters
                for sample
                in BAO_SAMPLES
            )

            if (
                bao_support
                != observed_bao
            ):

                raise RuntimeError(
                    "bao_support mismatch "
                    f"at {pos} {strand}"
                )


            larson_present = int(
                row[
                    "larson_present"
                ]
            )

            observed_larson = int(
                LARSON_SAMPLE
                in supporters
            )

            if (
                larson_present
                != observed_larson
            ):

                raise RuntimeError(
                    "larson_present mismatch "
                    f"at {pos} {strand}"
                )


            positive_id = (
                f"{CHROM}:{pos}:{strand}"
            )


            if positive_id in seen_ids:

                raise RuntimeError(
                    "Duplicate positive ID: "
                    f"{positive_id}"
                )


            seen_ids.add(
                positive_id
            )


            rows.append(
                {
                    "positive_id":
                        positive_id,

                    "position":
                        pos,

                    "strand":
                        strand,

                    "split":
                        split,

                    "support":
                        support,

                    "supporters":
                        supporters,

                    "sequence":
                        sequence,
                }
            )


            sequences.add(
                sequence
            )


            support_distribution[
                support
            ] += 1


    if not rows:

        raise RuntimeError(
            "No positives loaded"
        )


    return (
        rows,
        sequences,
        support_distribution,
    )


def hopcroft_karp(
    adjacency,
):

    pair_u = {
        u: None
        for u
        in adjacency
    }

    pair_v = {}

    dist = {}

    INF = 10**18


    def bfs():

        queue = deque()

        found_free = False

        for u in adjacency:

            if pair_u[
                u
            ] is None:

                dist[
                    u
                ] = 0

                queue.append(
                    u
                )

            else:

                dist[
                    u
                ] = INF


        while queue:

            u = (
                queue.popleft()
            )

            for v in adjacency[
                u
            ]:

                u2 = (
                    pair_v.get(
                        v
                    )
                )

                if u2 is None:

                    found_free = True

                elif (
                    dist[
                        u2
                    ]
                    == INF
                ):

                    dist[
                        u2
                    ] = (
                        dist[
                            u
                        ]
                        + 1
                    )

                    queue.append(
                        u2
                    )

        return found_free


    def dfs(u):

        for v in adjacency[
            u
        ]:

            u2 = (
                pair_v.get(
                    v
                )
            )

            if (
                u2 is None
                or
                (
                    dist.get(
                        u2,
                        INF,
                    )
                    ==
                    dist[
                        u
                    ]
                    + 1
                    and
                    dfs(
                        u2
                    )
                )
            ):

                pair_u[
                    u
                ] = v

                pair_v[
                    v
                ] = u

                return True


        dist[
            u
        ] = INF

        return False


    matching = 0


    while bfs():

        for u in adjacency:

            if pair_u[
                u
            ] is None:

                if dfs(
                    u
                ):

                    matching += 1


    return matching


def main():

    print(
        "============================================================"
    )
    print(
        "05_zanting - E. coli"
    )
    print(
        "Step 14: negative-candidate "
        "construction and feasibility audit"
    )
    print(
        "============================================================"
    )

    print(
        "Detectability rule:"
    )

    print(
        "  candidate must be detectable "
        "in ALL profiles supporting "
        "its paired positive"
    )

    print(
        "Pause-exclusion rule:"
    )

    print(
        "  candidate center must NOT be "
        "a called pause in ANY of 4 profiles"
    )

    print()


    genome = load_genome(
        REF
    )

    block_assignment = (
        load_block_assignment(
            BLOCK_FILE
        )
    )

    (
        hard_mask,
        hard_mask_intervals,
    ) = load_hard_mask(
        HARD_MASK_FILE
    )

    small_rna_ends = (
        load_small_rna_ends(
            SMALL_RNA_FILE
        )
    )

    (
        terminator_markers,
        terminator_count,
    ) = load_terminator_markers(
        TERMINATOR_FILE
    )


    print(
        "Reference N count:",
        genome.count("N"),
    )

    print(
        "rRNA/tRNA mask intervals:",
        hard_mask_intervals,
    )

    print(
        "Small/stable RNA exact ends:",
        len(
            small_rna_ends
        ),
    )

    print(
        "Intrinsic TES:",
        terminator_count,
    )

    print()


    # Whole-window exclusion masks.

    rrna_window_bad = (
        circular_window_sum(
            hard_mask,
            100,
            100,
        )
        > 0
    )


    terminator_window_bad = {}

    for strand in [
        "+",
        "-",
    ]:

        terminator_window_bad[
            strand
        ] = (
            circular_window_sum(
                terminator_markers[
                    strand
                ],
                100,
                100,
            )
            > 0
        )


    if "N" in genome:

        n_mask = np.fromiter(
            (
                base == "N"
                for base
                in genome
            ),
            dtype=bool,
            count=GENOME_LENGTH,
        )

        n_window_bad = (
            circular_window_sum(
                n_mask,
                100,
                100,
            )
            > 0
        )

    else:

        n_window_bad = np.zeros(
            GENOME_LENGTH,
            dtype=bool,
        )


    print(
        "============================================================"
    )
    print(
        "Build four-profile detectability masks"
    )
    print(
        "============================================================"
    )


    detectable = {}

    for sample in SAMPLES:

        detectable[
            sample
        ] = (
            load_detectable_positions(
                sample,
                hard_mask,
            )
        )

        print(
            sample,
            "detectable + =",
            int(
                detectable[
                    sample
                ][
                    "+"
                ].sum()
            ),
            "detectable - =",
            int(
                detectable[
                    sample
                ][
                    "-"
                ].sum()
            ),
        )


    print()

    print(
        "============================================================"
    )
    print(
        "Load union of all four-profile pause calls"
    )
    print(
        "============================================================"
    )


    (
        pause_union,
        per_sample_pause_n,
    ) = load_pause_union()


    for sample in SAMPLES:

        print(
            sample,
            "pause calls =",
            per_sample_pause_n[
                sample
            ],
        )


    print(
        "4-profile pause union +:",
        int(
            pause_union[
                "+"
            ].sum()
        ),
    )

    print(
        "4-profile pause union -:",
        int(
            pause_union[
                "-"
            ].sum()
        ),
    )


    (
        positives,
        positive_sequences,
        support_distribution,
    ) = load_positives(
        POSITIVE_FILE
    )


    print()

    print(
        "Final positives:",
        len(
            positives
        ),
    )

    print(
        "support 2:",
        support_distribution[
            2
        ],
    )

    print(
        "support 3:",
        support_distribution[
            3
        ],
    )

    print(
        "support 4:",
        support_distribution[
            4
        ],
    )


    sequence_cache = {}


    def candidate_sequence(
        position,
        strand,
    ):

        key = (
            position,
            strand,
        )

        if key not in sequence_cache:

            sequence_cache[
                key
            ] = (
                extract_201bp(
                    genome,
                    position,
                    strand,
                )
            )

        return sequence_cache[
            key
        ]


    stage = Counter()

    adjacency = defaultdict(
        set
    )

    support_zero_candidates = Counter()

    tmp_edge = Path(
        str(
            EDGE_FILE
        )
        + ".tmp"
    )

    if tmp_edge.exists():

        tmp_edge.unlink()


    unique_candidate_centers = set()


    with gzip.open(
        tmp_edge,
        "wt",
    ) as out:

        writer = csv.writer(
            out,
            delimiter="\t",
            lineterminator="\n",
        )

        writer.writerow(
            [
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
            ]
        )


        for positive in positives:

            positive_id = (
                positive[
                    "positive_id"
                ]
            )

            p = (
                positive[
                    "position"
                ]
            )

            strand = (
                positive[
                    "strand"
                ]
            )

            split = (
                positive[
                    "split"
                ]
            )

            supporters = (
                positive[
                    "supporters"
                ]
            )


            for distance in range(
                NEGATIVE_DISTANCE_MIN,
                NEGATIVE_DISTANCE_MAX + 1,
            ):

                if strand == "+":

                    choices = [
                        (
                            "upstream",
                            circular_position(
                                p
                                - distance
                            ),
                        ),
                        (
                            "downstream",
                            circular_position(
                                p
                                + distance
                            ),
                        ),
                    ]

                else:

                    choices = [
                        (
                            "upstream",
                            circular_position(
                                p
                                + distance
                            ),
                        ),
                        (
                            "downstream",
                            circular_position(
                                p
                                - distance
                            ),
                        ),
                    ]


                for (
                    direction,
                    candidate,
                ) in choices:

                    stage[
                        "raw_candidate_edges"
                    ] += 1


                    idx = (
                        candidate - 1
                    )


                    touched_blocks = (
                        touched_blocks_201(
                            candidate
                        )
                    )


                    touched_splits = {
                        block_assignment[
                            block
                        ]
                        for block
                        in touched_blocks
                    }


                    # Candidate's entire 201-bp window
                    # must belong to the SAME split
                    # as the paired positive.

                    if (
                        touched_splits
                        != {split}
                    ):

                        continue


                    stage[
                        "after_same_split_window"
                    ] += 1


                    # Support-profile-matched detectability:
                    # require detectability in every
                    # profile that supports THIS positive.

                    if not all(
                        detectable[
                            sample
                        ][
                            strand
                        ][
                            idx
                        ]
                        for sample
                        in supporters
                    ):

                        continue


                    stage[
                        "after_support_profile_detectability"
                    ] += 1


                    # Candidate center must not have
                    # been called as a pause in ANY
                    # of the four formal profiles.

                    if pause_union[
                        strand
                    ][
                        idx
                    ]:

                        continue


                    stage[
                        "after_no_pause_center"
                    ] += 1


                    if (
                        candidate,
                        strand,
                    ) in small_rna_ends:

                        continue


                    stage[
                        "after_no_smallRNA_3prime"
                    ] += 1


                    if rrna_window_bad[
                        idx
                    ]:

                        continue


                    stage[
                        "after_no_rRNA_tRNA_window"
                    ] += 1


                    if terminator_window_bad[
                        strand
                    ][
                        idx
                    ]:

                        continue


                    stage[
                        "after_no_terminator_window"
                    ] += 1


                    if n_window_bad[
                        idx
                    ]:

                        continue


                    stage[
                        "after_no_N_window"
                    ] += 1


                    sequence = (
                        candidate_sequence(
                            candidate,
                            strand,
                        )
                    )


                    # Avoid an exact sequence appearing
                    # with opposite labels.

                    if (
                        sequence
                        in positive_sequences
                    ):

                        continue


                    stage[
                        "final_candidate_edges"
                    ] += 1


                    candidate_key = (
                        strand,
                        candidate,
                    )


                    adjacency[
                        positive_id
                    ].add(
                        candidate_key
                    )


                    unique_candidate_centers.add(
                        candidate_key
                    )


                    writer.writerow(
                        [
                            positive_id,
                            p,
                            strand,
                            split,
                            positive[
                                "support"
                            ],
                            ",".join(
                                supporters
                            ),
                            direction,
                            distance,
                            candidate,
                            block_of_position(
                                candidate
                            ),
                            ",".join(
                                str(block)
                                for block
                                in touched_blocks
                            ),
                        ]
                    )


    expected_raw = (
        len(
            positives
        )
        *
        2
        *
        (
            NEGATIVE_DISTANCE_MAX
            - NEGATIVE_DISTANCE_MIN
            + 1
        )
    )


    if (
        stage[
            "raw_candidate_edges"
        ]
        != expected_raw
    ):

        raise RuntimeError(
            "Raw candidate-edge "
            "count conservation failed"
        )


    # Ensure zero-candidate positives are represented.

    for positive in positives:

        adjacency.setdefault(
            positive[
                "positive_id"
            ],
            set(),
        )


    option_counts = [
        len(
            adjacency[
                positive[
                    "positive_id"
                ]
            ]
        )
        for positive
        in positives
    ]


    zero_candidate_n = sum(
        n == 0
        for n
        in option_counts
    )


    for positive in positives:

        if (
            len(
                adjacency[
                    positive[
                        "positive_id"
                    ]
                ]
            )
            == 0
        ):

            support_zero_candidates[
                positive[
                    "support"
                ]
            ] += 1


    print()

    print(
        "============================================================"
    )
    print(
        "Candidate funnel"
    )
    print(
        "============================================================"
    )


    stage_order = [
        "raw_candidate_edges",
        "after_same_split_window",
        "after_support_profile_detectability",
        "after_no_pause_center",
        "after_no_smallRNA_3prime",
        "after_no_rRNA_tRNA_window",
        "after_no_terminator_window",
        "after_no_N_window",
        "final_candidate_edges",
    ]


    for key in stage_order:

        print(
            f"{key}:",
            stage[
                key
            ],
        )


    print()

    print(
        "============================================================"
    )
    print(
        "Candidate availability per positive"
    )
    print(
        "============================================================"
    )

    print(
        "positives:",
        len(
            positives
        ),
    )

    print(
        "positives with zero candidates:",
        zero_candidate_n,
    )

    print(
        "min candidates:",
        min(
            option_counts
        ),
    )

    print(
        "median candidates:",
        statistics.median(
            option_counts
        ),
    )

    print(
        "max candidates:",
        max(
            option_counts
        ),
    )

    print(
        "unique candidate centers:",
        len(
            unique_candidate_centers
        ),
    )


    print()

    print(
        "============================================================"
    )
    print(
        "Maximum unique 1:1 matching audit"
    )
    print(
        "============================================================"
    )


    group_summary = {}

    total_matching = 0


    for split in [
        "train",
        "val",
        "test",
    ]:

        for strand in [
            "+",
            "-",
        ]:

            group = (
                split,
                strand,
            )


            group_positive_ids = [
                positive[
                    "positive_id"
                ]
                for positive
                in positives
                if (
                    positive[
                        "split"
                    ],
                    positive[
                        "strand"
                    ],
                )
                == group
            ]


            group_adjacency = {
                positive_id:
                    adjacency[
                        positive_id
                    ]
                for positive_id
                in group_positive_ids
            }


            zero_in_group = sum(
                len(
                    group_adjacency[
                        positive_id
                    ]
                )
                == 0
                for positive_id
                in group_adjacency
            )


            matching = (
                hopcroft_karp(
                    group_adjacency
                )
            )


            total_matching += (
                matching
            )


            unique_candidates = set()

            for values in (
                group_adjacency.values()
            ):

                unique_candidates.update(
                    values
                )


            group_summary[
                group
            ] = {
                "positives":
                    len(
                        group_positive_ids
                    ),

                "zero_candidates":
                    zero_in_group,

                "unique_candidates":
                    len(
                        unique_candidates
                    ),

                "maximum_matching":
                    matching,

                "unmatched":
                    len(
                        group_positive_ids
                    )
                    - matching,
            }


            print()

            print(
                split,
                strand,
            )

            for key, value in (
                group_summary[
                    group
                ].items()
            ):

                print(
                    f"  {key}:",
                    value,
                )


    unmatched_total = (
        len(
            positives
        )
        - total_matching
    )


    print()

    print(
        "============================================================"
    )
    print(
        "Overall matching feasibility"
    )
    print(
        "============================================================"
    )

    print(
        "Maximum unique matches:",
        total_matching,
        "/",
        len(
            positives
        ),
    )

    print(
        "Unmatched:",
        unmatched_total,
    )


    summary = [
        (
            "positive_total",
            len(
                positives
            ),
        ),
        (
            "negative_distance_min",
            NEGATIVE_DISTANCE_MIN,
        ),
        (
            "negative_distance_max",
            NEGATIVE_DISTANCE_MAX,
        ),
        (
            "detectability_rule",
            "all_profiles_supporting_each_positive",
        ),
        (
            "pause_exclusion_profiles",
            len(
                SAMPLES
            ),
        ),

        *[
            (
                key,
                stage[
                    key
                ],
            )
            for key
            in stage_order
        ],

        (
            "unique_candidate_centers",
            len(
                unique_candidate_centers
            ),
        ),
        (
            "positives_with_zero_candidates",
            zero_candidate_n,
        ),
        (
            "min_candidates_per_positive",
            min(
                option_counts
            ),
        ),
        (
            "median_candidates_per_positive",
            statistics.median(
                option_counts
            ),
        ),
        (
            "max_candidates_per_positive",
            max(
                option_counts
            ),
        ),
        (
            "maximum_unique_matching_total",
            total_matching,
        ),
        (
            "unmatched_under_maximum_matching",
            unmatched_total,
        ),
        (
            "support_2_positives",
            support_distribution[
                2
            ],
        ),
        (
            "support_2_zero_candidates",
            support_zero_candidates[
                2
            ],
        ),
        (
            "support_3_positives",
            support_distribution[
                3
            ],
        ),
        (
            "support_3_zero_candidates",
            support_zero_candidates[
                3
            ],
        ),
        (
            "support_4_positives",
            support_distribution[
                4
            ],
        ),
        (
            "support_4_zero_candidates",
            support_zero_candidates[
                4
            ],
        ),
    ]


    for split in [
        "train",
        "val",
        "test",
    ]:

        for strand in [
            "+",
            "-",
        ]:

            prefix = (
                f"{split}_"
                + (
                    "plus"
                    if strand == "+"
                    else "minus"
                )
            )

            values = (
                group_summary[
                    (
                        split,
                        strand,
                    )
                ]
            )

            for metric in [
                "positives",
                "zero_candidates",
                "unique_candidates",
                "maximum_matching",
                "unmatched",
            ]:

                summary.append(
                    (
                        f"{prefix}_{metric}",
                        values[
                            metric
                        ],
                    )
                )


    tmp_summary = Path(
        str(
            SUMMARY_FILE
        )
        + ".tmp"
    )

    if tmp_summary.exists():

        tmp_summary.unlink()


    with tmp_summary.open(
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


    tmp_edge.replace(
        EDGE_FILE
    )

    tmp_summary.replace(
        SUMMARY_FILE
    )


    print()

    print(
        "Outputs:"
    )

    print(
        EDGE_FILE
    )

    print(
        SUMMARY_FILE
    )

    print()

    print(
        "STEP 14 PASS"
    )

    print(
        "This step audits matching feasibility; "
        "it does not yet choose final negatives."
    )


if __name__ == "__main__":
    main()
