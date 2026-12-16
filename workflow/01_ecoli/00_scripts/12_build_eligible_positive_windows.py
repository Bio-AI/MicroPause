#!/usr/bin/env python
# Required Conda environment: ruiyan
#SBATCH --job-name=ecoli_eligible_pos
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=workflow/01_ecoli/00_logs/12_build_eligible_positive_windows_%j.log
#SBATCH --open-mode=truncate

import sys
sys.dont_write_bytecode = True

import csv
import gzip
from collections import Counter
from pathlib import Path


# ============================================================
# 05_zanting - E. coli
# Step 12: build eligible positive 201-bp windows
#
# Input:
#   recurrent non-terminator pause centers
#
# For each pause:
#   1. extract a circular 201-bp genomic window
#   2. orient sequence in transcription direction
#   3. verify pause nucleotide at sequence index 100
#   4. annotate whole-window rRNA/tRNA overlap
#   5. annotate same-strand intrinsic TES in the window
#   6. retain only eligible positive windows
#
# Eligibility:
#   exclude if:
#     rRNA/tRNA overlap > 0 bp
#       OR
#     same-strand intrinsic TES occurs anywhere in 201 bp
#
# No historical result counts are hard-coded.
# ============================================================


ROOT = (Path(__file__).resolve().parents[2] / '01_ecoli')

REF = (
    ROOT
    / "00_reference"
    / "Ecoli_MG1655_NC_000913.3.fa"
)

POSITIVE_FILE = (
    ROOT
    / "09_terminator_filter"
    / "Ecoli_4profile_support_ge2.nonterminator_pauses.tsv.gz"
)

RRNA_TRNA_MASK = (
    ROOT
    / "00_reference"
    / "annotation"
    / "rRNA_tRNA_exclusion.bed"
)

TERMINATOR_FILE = (
    ROOT
    / "00_reference"
    / "annotation"
    / "Conway2014_intrinsic_terminators_NC_000913.3.tsv"
)

OUT_DIR = (
    ROOT
    / "10_eligible_positives"
)

OUT_FILE = (
    OUT_DIR
    / "Ecoli_4profile_support_ge2.eligible_positive_201bp.tsv.gz"
)

SUMMARY_FILE = (
    OUT_DIR
    / "positive_eligibility_summary.tsv"
)


CHROM = "NC_000913.3"
GENOME_LENGTH = 4_641_652

HALF_WINDOW = 100
WINDOW_LENGTH = 201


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


# ============================================================
# Reference genome
# ============================================================

def load_genome(path):

    if not path.is_file():
        raise RuntimeError(
            f"Missing reference genome: {path}"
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

    genome = "".join(parts)

    if len(genome) != GENOME_LENGTH:
        raise RuntimeError(
            "Reference length mismatch: "
            f"{len(genome)} != "
            f"{GENOME_LENGTH}"
        )

    bad = (
        set(genome)
        - set("ACGTN")
    )

    if bad:
        raise RuntimeError(
            f"Unexpected reference bases: {bad}"
        )

    return genome


# ============================================================
# rRNA/tRNA whole-region mask
# BED = 0-based, half-open
# ============================================================

def load_rrna_trna_mask(path):

    if not path.is_file():
        raise RuntimeError(
            f"Missing rRNA/tRNA mask: {path}"
        )

    mask = bytearray(
        GENOME_LENGTH
    )

    intervals = 0
    masked_bp = 0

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
                    f"Invalid BED line: "
                    f"{line.strip()}"
                )

            chrom = fields[0]
            start0 = int(fields[1])
            end0 = int(fields[2])

            if chrom != CHROM:
                raise RuntimeError(
                    f"Unexpected chromosome: {chrom}"
                )

            if not (
                0 <= start0
                < end0
                <= GENOME_LENGTH
            ):
                raise RuntimeError(
                    f"Invalid BED interval: "
                    f"{line.strip()}"
                )

            for index in range(
                start0,
                end0,
            ):

                if mask[index] == 0:
                    masked_bp += 1

                mask[index] = 1

            intervals += 1

    if intervals == 0:
        raise RuntimeError(
            "No rRNA/tRNA intervals loaded"
        )

    return (
        mask,
        intervals,
        masked_bp,
    )


# ============================================================
# Final strand-concordant intrinsic TES
# ============================================================

def load_intrinsic_tes(path):

    if not path.is_file():
        raise RuntimeError(
            f"Missing intrinsic TES file: {path}"
        )

    terminators = {
        "+": set(),
        "-": set(),
    }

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
            - set(reader.fieldnames)
        )

        if missing:
            raise RuntimeError(
                "Missing TES columns: "
                f"{sorted(missing)}"
            )

        for row in reader:

            if row["chrom"] != CHROM:
                raise RuntimeError(
                    "Unexpected TES chromosome: "
                    f"{row['chrom']}"
                )

            pos = int(
                row["position_1based"]
            )

            strand = row["strand"]

            if not (
                1 <= pos
                <= GENOME_LENGTH
            ):
                raise RuntimeError(
                    f"Invalid TES position: {pos}"
                )

            if strand not in {
                "+",
                "-",
            }:
                raise RuntimeError(
                    f"Invalid TES strand: {strand}"
                )

            if (
                pos
                in terminators[strand]
            ):
                raise RuntimeError(
                    "Duplicate intrinsic TES: "
                    f"{pos} {strand}"
                )

            terminators[
                strand
            ].add(pos)

    total = (
        len(terminators["+"])
        + len(terminators["-"])
    )

    if total == 0:
        raise RuntimeError(
            "No intrinsic TES loaded"
        )

    return terminators


# ============================================================
# Circular chromosome helpers
# ============================================================

def circular_position(pos):

    return (
        (pos - 1)
        % GENOME_LENGTH
    ) + 1


def extract_201bp(
    genome,
    center,
    strand,
):

    genomic_positions = [
        circular_position(
            center + offset
        )
        for offset in range(
            -HALF_WINDOW,
            HALF_WINDOW + 1,
        )
    ]

    raw_sequence = "".join(
        genome[
            pos - 1
        ]
        for pos
        in genomic_positions
    )

    if strand == "+":

        sequence = raw_sequence

    elif strand == "-":

        sequence = (
            reverse_complement(
                raw_sequence
            )
        )

    else:

        raise RuntimeError(
            f"Invalid strand: {strand}"
        )

    if (
        len(sequence)
        != WINDOW_LENGTH
    ):
        raise RuntimeError(
            "Sequence length != 201 "
            f"at {center} {strand}"
        )

    window_start = (
        genomic_positions[0]
    )

    window_end = (
        genomic_positions[-1]
    )

    wraps = int(
        center <= HALF_WINDOW
        or
        center
        >
        GENOME_LENGTH
        - HALF_WINDOW
    )

    return (
        sequence,
        genomic_positions,
        window_start,
        window_end,
        wraps,
    )


# ============================================================
# Main
# ============================================================

def main():

    print(
        "============================================================"
    )
    print(
        "05_zanting - E. coli"
    )
    print(
        "Step 12: eligible positive "
        "201-bp windows"
    )
    print(
        "============================================================"
    )

    genome = load_genome(
        REF
    )

    (
        rrna_trna_mask,
        rrna_trna_intervals,
        rrna_trna_bp,
    ) = load_rrna_trna_mask(
        RRNA_TRNA_MASK
    )

    terminators = (
        load_intrinsic_tes(
            TERMINATOR_FILE
        )
    )


    print(
        "Reference length:",
        len(genome),
    )

    print(
        "rRNA/tRNA mask intervals:",
        rrna_trna_intervals,
    )

    print(
        "rRNA/tRNA masked bp:",
        rrna_trna_bp,
    )

    print(
        "Intrinsic TES:",
        len(terminators["+"])
        + len(terminators["-"]),
    )

    print()


    if not POSITIVE_FILE.is_file():
        raise RuntimeError(
            "Missing recurrent "
            "non-terminator pause file: "
            f"{POSITIVE_FILE}"
        )


    # --------------------------------------------------------
    # Counters
    # --------------------------------------------------------

    input_n = 0

    eligible_n = 0

    rrna_overlap_n = 0
    terminator_window_n = 0
    both_n = 0
    excluded_union_n = 0

    wrap_n = 0
    n_containing_n = 0

    center_mismatch_n = 0
    length_error_n = 0

    input_strands = Counter()
    eligible_strands = Counter()

    input_support = Counter()
    eligible_support = Counter()
    excluded_support = Counter()

    all_sequence_counter = Counter()
    eligible_sequence_counter = Counter()

    seen_keys = set()


    tmp_out = Path(
        str(OUT_FILE)
        + ".tmp"
    )

    if tmp_out.exists():
        tmp_out.unlink()


    # --------------------------------------------------------
    # Extract, annotate, QC, and filter in one pass
    # --------------------------------------------------------

    with gzip.open(
        POSITIVE_FILE,
        "rt",
    ) as src, gzip.open(
        tmp_out,
        "wt",
    ) as dst:

        reader = csv.DictReader(
            src,
            delimiter="\t",
        )

        if reader.fieldnames is None:
            raise RuntimeError(
                "Input pause file "
                "has no header"
            )


        required = {
            "chrom",
            "position_1based",
            "strand",
            "support",
        }

        missing = (
            required
            - set(
                reader.fieldnames
            )
        )

        if missing:
            raise RuntimeError(
                "Missing input columns: "
                f"{sorted(missing)}"
            )


        output_fields = (
            reader.fieldnames
            + [
                "window_start_1based",
                "window_end_1based",
                "window_wraps_origin",
                "rRNA_tRNA_overlap_bp",
                "same_strand_intrinsic_TES_in_window",
                "sequence_201bp",
            ]
        )


        writer = csv.DictWriter(
            dst,
            fieldnames=output_fields,
            delimiter="\t",
            lineterminator="\n",
        )

        writer.writeheader()


        for row in reader:

            input_n += 1


            # ----------------------------------------------
            # Basic input validation
            # ----------------------------------------------

            if row["chrom"] != CHROM:
                raise RuntimeError(
                    "Unexpected pause chromosome: "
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

            support = int(
                row[
                    "support"
                ]
            )


            if not (
                1 <= pos
                <= GENOME_LENGTH
            ):
                raise RuntimeError(
                    f"Pause outside genome: "
                    f"{pos}"
                )


            if strand not in {
                "+",
                "-",
            }:
                raise RuntimeError(
                    f"Invalid pause strand: "
                    f"{strand}"
                )


            # Research-design criterion:
            # recurrent support >=2 of 4 profiles.

            if support not in {
                2,
                3,
                4,
            }:
                raise RuntimeError(
                    f"Unexpected support: "
                    f"{support}"
                )


            key = (
                pos,
                strand,
            )

            if key in seen_keys:
                raise RuntimeError(
                    "Duplicate pause key: "
                    f"{key}"
                )

            seen_keys.add(
                key
            )


            input_strands[
                strand
            ] += 1

            input_support[
                support
            ] += 1


            # ----------------------------------------------
            # Extract circular 201-bp window
            # ----------------------------------------------

            (
                sequence,
                genomic_positions,
                window_start,
                window_end,
                wraps,
            ) = extract_201bp(
                genome,
                pos,
                strand,
            )


            if (
                len(sequence)
                != WINDOW_LENGTH
            ):
                length_error_n += 1


            # ----------------------------------------------
            # Verify sequence index 100 = pause nucleotide -1
            # ----------------------------------------------

            genomic_pause_base = (
                genome[
                    pos - 1
                ]
            )


            if strand == "+":

                expected_center = (
                    genomic_pause_base
                )

            else:

                expected_center = (
                    reverse_complement(
                        genomic_pause_base
                    )
                )


            if (
                sequence[100]
                != expected_center
            ):
                center_mismatch_n += 1


            # ----------------------------------------------
            # Sequence N QC
            # ----------------------------------------------

            contains_n = (
                "N" in sequence
            )

            if contains_n:
                n_containing_n += 1


            if wraps:
                wrap_n += 1


            all_sequence_counter[
                sequence
            ] += 1


            # ----------------------------------------------
            # Whole-window rRNA/tRNA overlap
            # ----------------------------------------------

            rrna_overlap_bp = sum(
                rrna_trna_mask[
                    genomic_pos - 1
                ]
                for genomic_pos
                in genomic_positions
            )


            rrna_overlap = (
                rrna_overlap_bp
                > 0
            )


            # ----------------------------------------------
            # Same-strand intrinsic TES anywhere
            # in the 201-bp window
            # ----------------------------------------------

            position_set = set(
                genomic_positions
            )


            same_strand_tes = bool(
                position_set
                &
                terminators[
                    strand
                ]
            )


            if rrna_overlap:
                rrna_overlap_n += 1


            if same_strand_tes:
                terminator_window_n += 1


            if (
                rrna_overlap
                and same_strand_tes
            ):
                both_n += 1


            # ----------------------------------------------
            # Eligibility
            # ----------------------------------------------

            ineligible = (
                rrna_overlap
                or same_strand_tes
            )


            if ineligible:

                excluded_union_n += 1

                excluded_support[
                    support
                ] += 1

                continue


            # N is not an intended biological exclusion rule.
            # If an otherwise eligible window contains N,
            # stop so it can be investigated explicitly.

            if contains_n:
                raise RuntimeError(
                    "Eligible 201-bp window "
                    "contains N at "
                    f"{pos} {strand}"
                )


            # ----------------------------------------------
            # Write eligible positive window
            # ----------------------------------------------

            out_row = (
                row.copy()
            )

            out_row.update(
                {
                    "window_start_1based":
                        window_start,

                    "window_end_1based":
                        window_end,

                    "window_wraps_origin":
                        wraps,

                    "rRNA_tRNA_overlap_bp":
                        rrna_overlap_bp,

                    "same_strand_intrinsic_TES_in_window":
                        int(
                            same_strand_tes
                        ),

                    "sequence_201bp":
                        sequence,
                }
            )


            writer.writerow(
                out_row
            )


            eligible_n += 1

            eligible_strands[
                strand
            ] += 1

            eligible_support[
                support
            ] += 1

            eligible_sequence_counter[
                sequence
            ] += 1


    # --------------------------------------------------------
    # Internal QC
    # --------------------------------------------------------

    if (
        input_n
        !=
        excluded_union_n
        + eligible_n
    ):
        raise RuntimeError(
            "Count conservation failed"
        )


    expected_union = (
        rrna_overlap_n
        + terminator_window_n
        - both_n
    )

    if (
        expected_union
        != excluded_union_n
    ):
        raise RuntimeError(
            "Union exclusion "
            "calculation failed"
        )


    for support in [
        2,
        3,
        4,
    ]:

        if (
            input_support[support]
            !=
            eligible_support[support]
            +
            excluded_support[support]
        ):
            raise RuntimeError(
                "Support-specific count "
                "conservation failed "
                f"for support={support}"
            )


    if length_error_n != 0:
        raise RuntimeError(
            f"{length_error_n} "
            "windows not 201 bp"
        )


    if center_mismatch_n != 0:
        raise RuntimeError(
            f"{center_mismatch_n} "
            "center mismatches"
        )


    # --------------------------------------------------------
    # Duplicate-sequence descriptive QC
    # Do not remove duplicates here.
    # --------------------------------------------------------

    all_unique_sequences = len(
        all_sequence_counter
    )

    all_duplicate_groups = sum(
        count > 1
        for count
        in all_sequence_counter.values()
    )

    all_rows_in_duplicate_groups = sum(
        count
        for count
        in all_sequence_counter.values()
        if count > 1
    )


    eligible_unique_sequences = len(
        eligible_sequence_counter
    )

    eligible_duplicate_groups = sum(
        count > 1
        for count
        in eligible_sequence_counter.values()
    )

    eligible_rows_in_duplicate_groups = sum(
        count
        for count
        in eligible_sequence_counter.values()
        if count > 1
    )


    tmp_out.replace(
        OUT_FILE
    )


    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = [
        (
            "input_recurrent_nonterminator_pauses",
            input_n,
        ),

        (
            "window_length",
            WINDOW_LENGTH,
        ),

        (
            "pause_sequence_index_0based",
            100,
        ),

        (
            "pause_literature_coordinate",
            "-1",
        ),

        (
            "incoming_base_sequence_index_0based",
            101,
        ),

        (
            "incoming_literature_coordinate",
            "+1",
        ),

        (
            "input_plus_strand",
            input_strands["+"],
        ),

        (
            "input_minus_strand",
            input_strands["-"],
        ),

        (
            "windows_wrapping_origin",
            wrap_n,
        ),

        (
            "windows_with_rRNA_tRNA_overlap",
            rrna_overlap_n,
        ),

        (
            "windows_with_same_strand_intrinsic_TES",
            terminator_window_n,
        ),

        (
            "windows_in_both_exclusion_categories",
            both_n,
        ),

        (
            "excluded_union",
            excluded_union_n,
        ),

        (
            "eligible_positive_windows",
            eligible_n,
        ),

        (
            "eligible_plus_strand",
            eligible_strands["+"],
        ),

        (
            "eligible_minus_strand",
            eligible_strands["-"],
        ),

        (
            "input_support_2",
            input_support[2],
        ),

        (
            "excluded_support_2",
            excluded_support[2],
        ),

        (
            "eligible_support_2",
            eligible_support[2],
        ),

        (
            "input_support_3",
            input_support[3],
        ),

        (
            "excluded_support_3",
            excluded_support[3],
        ),

        (
            "eligible_support_3",
            eligible_support[3],
        ),

        (
            "input_support_4",
            input_support[4],
        ),

        (
            "excluded_support_4",
            excluded_support[4],
        ),

        (
            "eligible_support_4",
            eligible_support[4],
        ),

        (
            "windows_containing_N",
            n_containing_n,
        ),

        (
            "center_mismatch",
            center_mismatch_n,
        ),

        (
            "length_error",
            length_error_n,
        ),

        (
            "all_windows_unique_sequences",
            all_unique_sequences,
        ),

        (
            "all_windows_duplicate_sequence_groups",
            all_duplicate_groups,
        ),

        (
            "all_windows_rows_in_duplicate_groups",
            all_rows_in_duplicate_groups,
        ),

        (
            "eligible_unique_sequences",
            eligible_unique_sequences,
        ),

        (
            "eligible_duplicate_sequence_groups",
            eligible_duplicate_groups,
        ),

        (
            "eligible_rows_in_duplicate_groups",
            eligible_rows_in_duplicate_groups,
        ),
    ]


    with SUMMARY_FILE.open(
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


    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print(
        "===== Eligibility ====="
    )

    print(
        "Input recurrent non-terminator pauses:",
        input_n,
    )

    print(
        "Windows with rRNA/tRNA overlap:",
        rrna_overlap_n,
    )

    print(
        "Windows with same-strand intrinsic TES:",
        terminator_window_n,
    )

    print(
        "Windows in both categories:",
        both_n,
    )

    print(
        "Excluded union:",
        excluded_union_n,
    )

    print(
        "Eligible positive windows:",
        eligible_n,
    )

    print()


    print(
        "===== Sequence QC ====="
    )

    print(
        "Window length:",
        WINDOW_LENGTH,
    )

    print(
        "Pause sequence index:",
        100,
        "(literature -1)",
    )

    print(
        "Incoming-base sequence index:",
        101,
        "(literature +1)",
    )

    print(
        "Windows wrapping origin:",
        wrap_n,
    )

    print(
        "Windows containing N:",
        n_containing_n,
    )

    print(
        "Center mismatches:",
        center_mismatch_n,
    )

    print(
        "Length errors:",
        length_error_n,
    )

    print()


    print(
        "===== Eligible support distribution ====="
    )

    for support in [
        2,
        3,
        4,
    ]:

        print(
            f"support {support}/4:",
            "input=",
            input_support[support],
            "excluded=",
            excluded_support[support],
            "eligible=",
            eligible_support[support],
        )


    print()

    print(
        "===== Duplicate-sequence QC ====="
    )

    print(
        "All windows unique sequences:",
        all_unique_sequences,
    )

    print(
        "All duplicate sequence groups:",
        all_duplicate_groups,
    )

    print(
        "All rows in duplicate groups:",
        all_rows_in_duplicate_groups,
    )

    print(
        "Eligible unique sequences:",
        eligible_unique_sequences,
    )

    print(
        "Eligible duplicate sequence groups:",
        eligible_duplicate_groups,
    )

    print(
        "Eligible rows in duplicate groups:",
        eligible_rows_in_duplicate_groups,
    )

    print()


    print(
        "Output:",
        OUT_FILE,
    )

    print(
        "Summary:",
        SUMMARY_FILE,
    )

    print()

    print(
        "STEP 12 PASS"
    )

    print(
        "Eligible positive 201-bp "
        "window set generated."
    )


if __name__ == "__main__":
    main()
