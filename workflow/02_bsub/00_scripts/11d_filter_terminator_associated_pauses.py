#!/usr/bin/env python
# Required Conda environment: ruiyan
#SBATCH --job-name=bsub_terminator_filter
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=workflow/02_bsub/00_logs/11d_filter_terminator_associated_pauses_%j.log
#SBATCH --open-mode=truncate

import sys
sys.dont_write_bytecode = True

import csv
import gzip
from collections import Counter
from pathlib import Path


# ============================================================
# 05_zanting - B. subtilis
# Step 11d:
# filter intrinsic-terminator-associated recurrent pauses
#
# Input recurrent definition:
#   exact genomic coordinate
#   + exact transcription strand
#   + support >=2 of 3 WT replicates
#
# Terminator-associated pause definition:
#   + strand: POT ... POT+4
#   - strand: POT ... POT-4
#
# Matching is exact coordinate + exact strand.
# ============================================================


ROOT = (Path(__file__).resolve().parents[2] / '02_bsub')

IN_FILE = (
    ROOT
    / "08_recurrent_pauses"
    / "Bsub_3rep_support_ge2.pauses.tsv.gz"
)

ANN = (
    ROOT
    / "00_reference"
    / "annotation"
)

TES_FILE = (
    ANN
    / "eLife61880_intrinsic_terminators_NC_000964.3.tsv"
)

MASK_FILE = (
    ANN
    / "terminator_pause_exclusion.tsv"
)

OUT_DIR = (
    ROOT
    / "09_terminator_filter"
)

OUT_FILE = (
    OUT_DIR
    / "Bsub_3rep_support_ge2.nonterminator_pauses.tsv.gz"
)

SUMMARY_FILE = (
    OUT_DIR
    / "terminator_filter_summary.tsv"
)


CHROM = "NC_000964.3"
GENOME_LENGTH = 4_215_606

EXPECTED_TERMINATORS = 1400
EXPECTED_MASK_POSITIONS = 6992
EXPECTED_INPUT_PAUSES = 31188


OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Load canonical intrinsic terminators
# ============================================================

def load_terminators():

    if not TES_FILE.is_file():
        raise RuntimeError(
            f"Missing terminator table: {TES_FILE}"
        )

    terminators = []

    with TES_FILE.open() as handle:

        reader = csv.DictReader(
            handle,
            delimiter="\t",
        )

        required = {
            "chrom",
            "position_1based",
            "strand",
        }

        if not required.issubset(
            set(reader.fieldnames or [])
        ):
            raise RuntimeError(
                "Terminator table missing "
                "required columns"
            )

        for row in reader:

            chrom = row["chrom"]

            pos = int(
                row["position_1based"]
            )

            strand = row["strand"]


            if chrom != CHROM:
                raise RuntimeError(
                    f"Unexpected chromosome: "
                    f"{chrom}"
                )


            if not (
                1 <= pos <= GENOME_LENGTH
            ):
                raise RuntimeError(
                    f"Invalid terminator "
                    f"coordinate: {pos}"
                )


            if strand not in {
                "+",
                "-",
            }:
                raise RuntimeError(
                    f"Invalid terminator "
                    f"strand: {strand}"
                )


            terminators.append(
                (
                    pos,
                    strand,
                )
            )


    if (
        len(terminators)
        != EXPECTED_TERMINATORS
    ):
        raise RuntimeError(
            f"Expected "
            f"{EXPECTED_TERMINATORS} "
            f"terminators, found "
            f"{len(terminators)}"
        )


    if (
        len(terminators)
        != len(set(terminators))
    ):
        raise RuntimeError(
            "Duplicate terminator POT+strand"
        )


    return terminators


# ============================================================
# Independently reconstruct the 5-nt exclusion mask
# ============================================================

def build_mask_from_terminators(
    terminators,
):

    mask = set()
    distance_lookup = {}


    for pot, strand in terminators:

        for distance in range(5):

            if strand == "+":
                raw_pos = (
                    pot + distance
                )

            else:
                raw_pos = (
                    pot - distance
                )


            pos = (
                (raw_pos - 1)
                % GENOME_LENGTH
            ) + 1


            key = (
                pos,
                strand,
            )


            mask.add(
                key
            )


            if key not in distance_lookup:

                distance_lookup[
                    key
                ] = distance

            else:

                distance_lookup[
                    key
                ] = min(
                    distance_lookup[key],
                    distance,
                )


    return (
        mask,
        distance_lookup,
    )


# ============================================================
# Load the mask written by Step 11c
# ============================================================

def load_mask_file():

    if not MASK_FILE.is_file():
        raise RuntimeError(
            f"Missing mask file: "
            f"{MASK_FILE}"
        )

    mask = set()


    with MASK_FILE.open() as handle:

        reader = csv.DictReader(
            handle,
            delimiter="\t",
        )


        required = {
            "chrom",
            "position_1based",
            "strand",
            "source_POT",
        }


        if not required.issubset(
            set(reader.fieldnames or [])
        ):
            raise RuntimeError(
                "Mask file missing "
                "required columns"
            )


        for row in reader:

            chrom = row["chrom"]

            pos = int(
                row["position_1based"]
            )

            strand = row["strand"]


            if chrom != CHROM:
                raise RuntimeError(
                    f"Unexpected mask "
                    f"chromosome: {chrom}"
                )


            if not (
                1 <= pos <= GENOME_LENGTH
            ):
                raise RuntimeError(
                    f"Invalid mask "
                    f"position: {pos}"
                )


            if strand not in {
                "+",
                "-",
            }:
                raise RuntimeError(
                    f"Invalid mask "
                    f"strand: {strand}"
                )


            key = (
                pos,
                strand,
            )


            if key in mask:
                raise RuntimeError(
                    f"Duplicate mask "
                    f"position+strand: {key}"
                )


            mask.add(
                key
            )


    if (
        len(mask)
        != EXPECTED_MASK_POSITIONS
    ):
        raise RuntimeError(
            f"Expected "
            f"{EXPECTED_MASK_POSITIONS} "
            f"mask positions, found "
            f"{len(mask)}"
        )


    return mask


# ============================================================
# Main
# ============================================================

def main():

    print(
        "============================================================"
    )

    print(
        "05_zanting - B. subtilis"
    )

    print(
        "Step 11d: filter intrinsic "
        "terminator-associated recurrent pauses"
    )

    print(
        "============================================================"
    )


    print(
        "Input recurrent definition:"
    )

    print(
        "  exact coordinate "
        "+ exact transcription strand"
    )

    print(
        "  support >=2 of 3 WT replicates"
    )

    print()


    if not IN_FILE.is_file():
        raise RuntimeError(
            f"Missing recurrent pause file: "
            f"{IN_FILE}"
        )


    # --------------------------------------------------------
    # Load terminators and independently reconstruct mask
    # --------------------------------------------------------

    terminators = (
        load_terminators()
    )


    (
        reconstructed_mask,
        distance_lookup,
    ) = build_mask_from_terminators(
        terminators
    )


    file_mask = (
        load_mask_file()
    )


    if (
        reconstructed_mask
        != file_mask
    ):
        raise RuntimeError(
            "Step 11c mask does not match "
            "mask independently reconstructed "
            "from terminator table"
        )


    print(
        "Intrinsic terminators:",
        len(terminators),
    )

    print(
        "Strand-specific exclusion positions:",
        len(file_mask),
    )

    print(
        "Terminator mask internal QC: PASS"
    )

    print()


    # --------------------------------------------------------
    # Filter recurrent pauses
    # --------------------------------------------------------

    tmp_out = Path(
        str(OUT_FILE) + ".tmp"
    )


    if tmp_out.exists():
        tmp_out.unlink()


    input_n = 0
    removed_n = 0
    kept_n = 0

    input_support = Counter()
    removed_support = Counter()
    kept_support = Counter()

    removed_by_offset = Counter()

    seen_keys = set()


    with gzip.open(
        IN_FILE,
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
                "Input recurrent pause "
                "file has no header"
            )


        required = {
            "chrom",
            "position_1based",
            "strand",
            "support",
        }


        missing = (
            required
            - set(reader.fieldnames)
        )


        if missing:
            raise RuntimeError(
                "Missing required columns: "
                f"{sorted(missing)}"
            )


        writer = csv.DictWriter(
            dst,
            fieldnames=reader.fieldnames,
            delimiter="\t",
            lineterminator="\n",
        )


        writer.writeheader()


        for row in reader:

            input_n += 1


            if row["chrom"] != CHROM:
                raise RuntimeError(
                    f"Unexpected chromosome: "
                    f"{row['chrom']}"
                )


            pos = int(
                row["position_1based"]
            )

            strand = row["strand"]

            support = int(
                row["support"]
            )


            if not (
                1 <= pos <= GENOME_LENGTH
            ):
                raise RuntimeError(
                    f"Invalid pause coordinate: "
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


            if support not in {
                2,
                3,
            }:
                raise RuntimeError(
                    f"Unexpected recurrent "
                    f"support: {support}"
                )


            key = (
                pos,
                strand,
            )


            if key in seen_keys:
                raise RuntimeError(
                    f"Duplicate recurrent "
                    f"pause key: {key}"
                )


            seen_keys.add(
                key
            )


            input_support[
                support
            ] += 1


            # Exact coordinate + exact strand
            if key in file_mask:

                removed_n += 1

                removed_support[
                    support
                ] += 1

                removed_by_offset[
                    distance_lookup[key]
                ] += 1


            else:

                writer.writerow(
                    row
                )

                kept_n += 1

                kept_support[
                    support
                ] += 1


    if input_n != EXPECTED_INPUT_PAUSES:
        raise RuntimeError(
            f"Expected "
            f"{EXPECTED_INPUT_PAUSES} "
            f"input recurrent pauses, "
            f"found {input_n}"
        )


    if (
        removed_n
        + kept_n
        != input_n
    ):
        raise RuntimeError(
            "Input/removed/kept "
            "count conservation failed"
        )


    for support in [
        2,
        3,
    ]:

        if (
            removed_support[support]
            + kept_support[support]
            != input_support[support]
        ):
            raise RuntimeError(
                f"Support={support} "
                "count conservation failed"
            )


    tmp_out.replace(
        OUT_FILE
    )


    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary_rows = [
        (
            "input_recurrent_pauses",
            input_n,
        ),

        (
            "terminator_associated_removed",
            removed_n,
        ),

        (
            "nonterminator_pauses_kept",
            kept_n,
        ),

        (
            "input_support_2",
            input_support[2],
        ),

        (
            "input_support_3",
            input_support[3],
        ),

        (
            "removed_support_2",
            removed_support[2],
        ),

        (
            "removed_support_3",
            removed_support[3],
        ),

        (
            "kept_support_2",
            kept_support[2],
        ),

        (
            "kept_support_3",
            kept_support[3],
        ),
    ]


    for offset in range(5):

        summary_rows.append(
            (
                f"removed_offset_{offset}",
                removed_by_offset[offset],
            )
        )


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
            summary_rows
        )


    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print(
        "Input recurrent pauses:",
        input_n,
    )

    print(
        "Terminator-associated removed:",
        removed_n,
    )

    print(
        "Non-terminator pauses kept:",
        kept_n,
    )

    print()


    print(
        "===== Removed by offset from POT ====="
    )


    for offset in range(5):

        print(
            f"offset {offset}:",
            removed_by_offset[offset],
        )


    print()


    print(
        "===== Support QC ====="
    )


    for support in [
        2,
        3,
    ]:

        print(
            f"support={support}:",
            "input",
            input_support[support],
            "removed",
            removed_support[support],
            "kept",
            kept_support[support],
        )


    print()


    print(
        "===== Output files ====="
    )


    print(
        OUT_FILE.name,
        OUT_FILE.stat().st_size,
    )

    print(
        SUMMARY_FILE.name,
        SUMMARY_FILE.stat().st_size,
    )


    print()

    print(
        "STEP 11d PASS"
    )

    print(
        "Intrinsic-terminator-associated "
        "recurrent pauses were removed."
    )


if __name__ == "__main__":
    main()
