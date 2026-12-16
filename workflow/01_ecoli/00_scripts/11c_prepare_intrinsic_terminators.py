#!/usr/bin/env python
# Required Conda environment: ruiyan
#SBATCH --job-name=ecoli_intrinsic_tes
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=workflow/01_ecoli/00_logs/11c_prepare_intrinsic_terminators_%j.log
#SBATCH --open-mode=truncate

import sys
sys.dont_write_bytecode = True

import csv
from collections import Counter
from pathlib import Path


ROOT = (Path(__file__).resolve().parents[2] / '01_ecoli')
ANN = ROOT / "00_reference" / "annotation"

IN_FILE = (
    ANN / "Conway2014_TransTermHP_TES_liftover.tsv"
)

TES_FILE = (
    ANN / "Conway2014_intrinsic_terminators_NC_000913.3.tsv"
)

MASK_FILE = (
    ANN / "terminator_pause_exclusion.tsv"
)

CHROM = "NC_000913.3"
GENOME_LENGTH = 4_641_652


# ============================================================
# Determine whether the TransTermHP annotation is concordant
# with the TES strand recorded in Conway Table S3.
# ============================================================

def strand_is_concordant(note_class, strand):

    if note_class == "TransTermHP_confirmed":
        return True

    if note_class == "TransTermHP_scored_Neg":
        return strand == "-"

    if note_class == "TransTermHP_scored_Pos":
        return strand == "+"

    if note_class == "TransTermHP_for_Pos":
        return strand == "+"

    raise RuntimeError(
        f"Unexpected TransTermHP note class: {note_class}"
    )


def main():

    if not IN_FILE.is_file():
        raise RuntimeError(
            f"Missing liftover table: {IN_FILE}"
        )

    kept = []
    excluded = []

    with IN_FILE.open() as handle:

        reader = csv.DictReader(
            handle,
            delimiter="\t",
        )

        for row in reader:

            if not row["liftover_status"].startswith("mapped"):
                raise RuntimeError(
                    "Encountered unmapped TES in Step 11c"
                )

            strand = row["strand"]

            if strand not in {"+", "-"}:
                raise RuntimeError(
                    f"Invalid strand: {strand}"
                )

            new_pos = int(
                row["new_position_1based"]
            )

            if not (
                1 <= new_pos <= GENOME_LENGTH
            ):
                raise RuntimeError(
                    f"Invalid lifted coordinate: {new_pos}"
                )

            note_class = row[
                "transterm_note_class"
            ]

            if strand_is_concordant(
                note_class,
                strand,
            ):
                kept.append(row)

            else:
                excluded.append(row)


    if len(kept) + len(excluded) == 0:
        raise RuntimeError(
            "No TransTermHP records loaded"
        )


    # --------------------------------------------------------
    # Validate unique final TES keys
    # --------------------------------------------------------

    keys = [
        (
            int(r["new_position_1based"]),
            r["strand"],
        )
        for r in kept
    ]

    if len(keys) != len(set(keys)):
        raise RuntimeError(
            "Duplicate final TES position+strand"
        )


    kept.sort(
        key=lambda r: (
            int(
                r["new_position_1based"]
            ),
            r["strand"],
        )
    )


    # --------------------------------------------------------
    # Write final strand-concordant TES table
    # --------------------------------------------------------

    tes_fields = [
        "chrom",
        "position_1based",
        "strand",
        "gene",
        "source",
        "old_reference",
        "old_position_1based",
        "selection_reason",
    ]

    tes_tmp = Path(
        str(TES_FILE) + ".tmp"
    )

    with tes_tmp.open(
        "w",
        newline="",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=tes_fields,
            delimiter="\t",
            lineterminator="\n",
        )

        writer.writeheader()

        for row in kept:

            writer.writerow(
                {
                    "chrom":
                        CHROM,

                    "position_1based":
                        row["new_position_1based"],

                    "strand":
                        row["strand"],

                    "gene":
                        row["gene"],

                    "source":
                        "Conway2014_TableS3_TransTermHP",

                    "old_reference":
                        row["old_reference"],

                    "old_position_1based":
                        row["old_position_1based"],

                    "selection_reason":
                        "strand_concordant_intrinsic_TES",
                }
            )

    tes_tmp.replace(
        TES_FILE
    )


    # --------------------------------------------------------
    # Build strand-specific 5-nt terminator exclusion mask
    #
    # + strand:
    #   TES, TES+1, ..., TES+4
    #
    # - strand:
    #   TES, TES-1, ..., TES-4
    #
    # Coordinates treated circularly.
    # --------------------------------------------------------

    mask = set()
    source = {}
    wrapped = 0


    for row in kept:

        tes = int(
            row["new_position_1based"]
        )

        strand = row["strand"]

        for distance in range(5):

            if strand == "+":
                raw_pos = tes + distance
            else:
                raw_pos = tes - distance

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

            mask.add(key)

            source.setdefault(
                key,
                [],
            ).append(tes)


    mask_tmp = Path(
        str(MASK_FILE) + ".tmp"
    )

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
                "source_TES",
            ]
        )

        for pos, strand in sorted(
            mask,
            key=lambda x: (
                x[0],
                x[1],
            ),
        ):

            source_tes = ",".join(
                str(x)
                for x in sorted(
                    source[
                        (pos, strand)
                    ]
                )
            )

            writer.writerow(
                [
                    CHROM,
                    pos,
                    strand,
                    source_tes,
                ]
            )

    mask_tmp.replace(
        MASK_FILE
    )


    # --------------------------------------------------------
    # Descriptive QC
    # --------------------------------------------------------

    excluded_classes = Counter(
        (
            r["transterm_note_class"],
            r["strand"],
        )
        for r in excluded
    )


    plus_n = sum(
        r["strand"] == "+"
        for r in kept
    )

    minus_n = sum(
        r["strand"] == "-"
        for r in kept
    )


    print(
        "============================================================"
    )
    print(
        "05_zanting - E. coli"
    )
    print(
        "Step 11c: strand-concordant intrinsic terminators"
    )
    print(
        "============================================================"
    )

    print(
        "Input explicit TransTermHP TES:",
        len(kept) + len(excluded),
    )

    print(
        "Final strand-concordant TES:",
        len(kept),
    )

    print(
        "Excluded opposite-strand hits:",
        len(excluded),
    )

    print()

    print(
        "Final plus-strand TES:",
        plus_n,
    )

    print(
        "Final minus-strand TES:",
        minus_n,
    )

    print()

    print(
        "===== Excluded classes ====="
    )

    for key in sorted(
        excluded_classes
    ):
        print(
            key,
            excluded_classes[key],
        )

    print()

    print(
        "Raw 5-nt mask positions:",
        len(kept) * 5,
    )

    print(
        "Unique strand-specific exclusion positions:",
        len(mask),
    )

    print(
        "Circularly wrapped positions:",
        wrapped,
    )

    print()

    print(
        "TES output:",
        TES_FILE,
    )

    print(
        "Mask output:",
        MASK_FILE,
    )

    print()

    print(
        "STEP 11c PASS"
    )

    print(
        "No recurrent pauses were filtered in this step."
    )


if __name__ == "__main__":
    main()
