#!/usr/bin/env python
# Required Conda environment: ruiyan
#SBATCH --job-name=bsub_intrinsic_terminators
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=workflow/02_bsub/00_logs/11c_prepare_intrinsic_terminators_%j.log
#SBATCH --open-mode=truncate

import sys
sys.dont_write_bytecode = True

import csv
import hashlib
import warnings
from collections import Counter
from pathlib import Path

import openpyxl


# ============================================================
# 05_zanting - B. subtilis
# Step 11c: prepare intrinsic terminators and pause-exclusion mask
#
# Source:
#   eLife 61880 Supplementary file 2
#
# Terminator definition:
#   POT = genomic coordinate of identified intrinsic terminator
#   Strand = transcription strand
#
# Pause exclusion:
#   + strand: POT, POT+1, POT+2, POT+3, POT+4
#   - strand: POT, POT-1, POT-2, POT-3, POT-4
#
# Coordinates are treated circularly.
#
# No recurrent pause is filtered in this step.
# ============================================================


ROOT = (Path(__file__).resolve().parents[2] / '02_bsub')

ANN = (
    ROOT
    / "00_reference"
    / "annotation"
)

SOURCE_XLSX = (
    ANN
    / "elife-61880-supp2-v2.xlsx"
)

TES_FILE = (
    ANN
    / "eLife61880_intrinsic_terminators_NC_000964.3.tsv"
)

MASK_FILE = (
    ANN
    / "terminator_pause_exclusion.tsv"
)


CHROM = "NC_000964.3"
GENOME_LENGTH = 4_215_606

EXPECTED_SOURCE_SHA256 = (
    "a02ac3336ab7dc1f6284a128b66608b8cfe63cb81447b284e819febe22954d3e"
)

EXPECTED_TERMINATORS = 1400
EXPECTED_PLUS = 667
EXPECTED_MINUS = 733

SHEETS = [
    "NusA depletion",
    "nusG deletion",
    "NusA depletion nusG deletion",
]


# Suppress harmless Excel-extension warning.
# The source workbook is read only and is never rewritten.
warnings.filterwarnings(
    "ignore",
    message=(
        "Unknown extension is not supported "
        "and will be removed"
    ),
)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def normalize_int(value, label):

    if value is None:
        raise RuntimeError(
            f"Missing integer value: {label}"
        )

    numeric = float(value)

    if not numeric.is_integer():
        raise RuntimeError(
            f"Non-integer value for {label}: "
            f"{value}"
        )

    return int(numeric)


def load_sheet(ws):

    rows = []

    header = [
        cell.value
        for cell in ws[1]
    ]

    expected_first_four = [
        "POT",
        "Strand",
        "Relative Position",
        "%T (WT)",
    ]

    if header[:4] != expected_first_four:
        raise RuntimeError(
            f"{ws.title}: unexpected first four columns.\n"
            f"Expected: {expected_first_four}\n"
            f"Found:    {header[:4]}"
        )


    if header[6:] != [
        "upstream sequence",
        "predicted terminator hairpin sequence",
        "downstream sequence",
        "ΔG-Hairpin (kcal/mol)",
    ]:
        raise RuntimeError(
            f"{ws.title}: unexpected invariant "
            "sequence/energy columns"
        )


    for row in ws.iter_rows(
        min_row=2,
        values_only=True,
    ):

        if row[0] is None:
            continue

        pot = normalize_int(
            row[0],
            f"{ws.title}: POT",
        )

        strand = str(
            row[1]
        ).strip()

        if not (
            1 <= pot <= GENOME_LENGTH
        ):
            raise RuntimeError(
                f"{ws.title}: invalid POT "
                f"{pot}"
            )

        if strand not in {
            "+",
            "-",
        }:
            raise RuntimeError(
                f"{ws.title}: invalid strand "
                f"{strand}"
            )

        record = {
            "pot":
                pot,

            "strand":
                strand,

            "relative_position":
                row[2],

            "wt_termination_efficiency":
                row[3],

            "upstream_sequence":
                row[6],

            "hairpin_sequence":
                row[7],

            "downstream_sequence":
                row[8],

            "deltaG_hairpin":
                row[9],
        }

        rows.append(record)


    if len(rows) != EXPECTED_TERMINATORS:
        raise RuntimeError(
            f"{ws.title}: expected "
            f"{EXPECTED_TERMINATORS} records, "
            f"found {len(rows)}"
        )


    keys = [
        (
            row["pot"],
            row["strand"],
        )
        for row in rows
    ]


    if len(keys) != len(set(keys)):
        raise RuntimeError(
            f"{ws.title}: duplicate "
            "POT+strand keys"
        )


    return rows


def invariant_signature(rows):

    return [
        (
            row["pot"],
            row["strand"],
            row["relative_position"],
            row["wt_termination_efficiency"],
            row["upstream_sequence"],
            row["hairpin_sequence"],
            row["downstream_sequence"],
            row["deltaG_hairpin"],
        )
        for row in rows
    ]


def main():

    print(
        "============================================================"
    )

    print(
        "05_zanting - B. subtilis"
    )

    print(
        "Step 11c: prepare intrinsic terminators"
    )

    print(
        "============================================================"
    )


    # --------------------------------------------------------
    # Source validation
    # --------------------------------------------------------

    if not SOURCE_XLSX.is_file():
        raise RuntimeError(
            f"Missing source Excel: "
            f"{SOURCE_XLSX}"
        )


    source_sha256 = sha256_file(
        SOURCE_XLSX
    )


    print(
        "Source SHA256:",
        source_sha256,
    )


    if (
        source_sha256
        != EXPECTED_SOURCE_SHA256
    ):
        raise RuntimeError(
            "Source Excel SHA256 mismatch"
        )


    print(
        "Source SHA256 validation: PASS"
    )

    print()


    # --------------------------------------------------------
    # Read workbook
    # --------------------------------------------------------

    wb = openpyxl.load_workbook(
        SOURCE_XLSX,
        read_only=True,
        data_only=True,
    )


    for sheet in SHEETS:

        if sheet not in wb.sheetnames:
            raise RuntimeError(
                f"Missing worksheet: {sheet}"
            )


    datasets = {}


    for sheet in SHEETS:

        rows = load_sheet(
            wb[sheet]
        )

        datasets[
            sheet
        ] = rows

        print(
            f"{sheet}: "
            f"{len(rows)} unique terminators"
        )


    print()


    # --------------------------------------------------------
    # Verify that all three sheets describe the same
    # WT intrinsic terminator set.
    # --------------------------------------------------------

    canonical_signature = (
        invariant_signature(
            datasets[SHEETS[0]]
        )
    )


    for sheet in SHEETS[1:]:

        if (
            invariant_signature(
                datasets[sheet]
            )
            != canonical_signature
        ):
            raise RuntimeError(
                f"{sheet}: WT terminator "
                "definition differs from "
                f"{SHEETS[0]}"
            )


    print(
        "Three-sheet WT terminator "
        "identity check: PASS"
    )


    # Use first sheet as canonical representation.
    terminators = (
        datasets[SHEETS[0]]
    )


    strand_counts = Counter(
        row["strand"]
        for row in terminators
    )


    if (
        strand_counts["+"] != EXPECTED_PLUS
        or strand_counts["-"] != EXPECTED_MINUS
    ):
        raise RuntimeError(
            "Unexpected strand counts: "
            f"{dict(strand_counts)}"
        )


    print(
        "Plus-strand terminators:",
        strand_counts["+"],
    )

    print(
        "Minus-strand terminators:",
        strand_counts["-"],
    )

    print(
        "Total intrinsic terminators:",
        len(terminators),
    )

    print()


    # --------------------------------------------------------
    # Write canonical terminator table
    # --------------------------------------------------------

    tes_tmp = Path(
        str(TES_FILE) + ".tmp"
    )


    if tes_tmp.exists():
        tes_tmp.unlink()


    with tes_tmp.open(
        "w",
        newline="",
    ) as handle:

        fields = [
            "chrom",
            "position_1based",
            "strand",
            "relative_position",
            "wt_termination_efficiency_pct",
            "upstream_sequence",
            "predicted_terminator_hairpin_sequence",
            "downstream_sequence",
            "deltaG_hairpin_kcal_mol",
            "source",
        ]


        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            delimiter="\t",
            lineterminator="\n",
        )

        writer.writeheader()


        for row in terminators:

            writer.writerow(
                {
                    "chrom":
                        CHROM,

                    "position_1based":
                        row["pot"],

                    "strand":
                        row["strand"],

                    "relative_position":
                        row["relative_position"],

                    "wt_termination_efficiency_pct":
                        row[
                            "wt_termination_efficiency"
                        ],

                    "upstream_sequence":
                        row["upstream_sequence"],

                    "predicted_terminator_hairpin_sequence":
                        row["hairpin_sequence"],

                    "downstream_sequence":
                        row["downstream_sequence"],

                    "deltaG_hairpin_kcal_mol":
                        row["deltaG_hairpin"],

                    "source":
                        "eLife61880_Supplementary_file_2",
                }
            )


    tes_tmp.replace(
        TES_FILE
    )


    # --------------------------------------------------------
    # Build strand-specific POT + downstream 0-4 nt mask
    #
    # + strand:
    #   POT, POT+1, ..., POT+4
    #
    # - strand:
    #   POT, POT-1, ..., POT-4
    #
    # Circular genome coordinates.
    # --------------------------------------------------------

    mask = set()
    source_pots = {}

    wrapped = 0


    for row in terminators:

        pot = row["pot"]
        strand = row["strand"]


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


            if pos != raw_pos:
                wrapped += 1


            key = (
                pos,
                strand,
            )


            mask.add(
                key
            )


            source_pots.setdefault(
                key,
                set(),
            ).add(
                pot
            )


    mask_tmp = Path(
        str(MASK_FILE) + ".tmp"
    )


    if mask_tmp.exists():
        mask_tmp.unlink()


    with mask_tmp.open(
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
                "chrom",
                "position_1based",
                "strand",
                "source_POT",
            ]
        )


        for pos, strand in sorted(
            mask,
            key=lambda x: (
                x[0],
                x[1],
            ),
        ):

            sources = ",".join(
                str(x)
                for x in sorted(
                    source_pots[
                        (
                            pos,
                            strand,
                        )
                    ]
                )
            )


            writer.writerow(
                [
                    CHROM,
                    pos,
                    strand,
                    sources,
                ]
            )


    mask_tmp.replace(
        MASK_FILE
    )


    # --------------------------------------------------------
    # Final QC/report
    # --------------------------------------------------------

    print(
        "Raw 5-nt mask positions:",
        len(terminators) * 5,
    )

    print(
        "Unique strand-specific "
        "exclusion positions:",
        len(mask),
    )

    print(
        "Circularly wrapped positions:",
        wrapped,
    )

    print()


    print(
        "Terminator table:",
        TES_FILE,
    )

    print(
        "Pause-exclusion mask:",
        MASK_FILE,
    )

    print()


    if (
        not TES_FILE.is_file()
        or TES_FILE.stat().st_size == 0
    ):
        raise RuntimeError(
            "Final terminator table missing/empty"
        )


    if (
        not MASK_FILE.is_file()
        or MASK_FILE.stat().st_size == 0
    ):
        raise RuntimeError(
            "Final terminator mask missing/empty"
        )


    print(
        "STEP 11c PASS"
    )

    print(
        "No recurrent pauses were filtered "
        "in this step."
    )


if __name__ == "__main__":
    main()
