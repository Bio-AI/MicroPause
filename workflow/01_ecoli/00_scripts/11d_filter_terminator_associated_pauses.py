#!/usr/bin/env python
# Required Conda environment: ruiyan
#SBATCH --job-name=ecoli_terminator_filter
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=workflow/01_ecoli/00_logs/11d_filter_terminator_associated_pauses_%j.log
#SBATCH --open-mode=truncate

import sys
sys.dont_write_bytecode = True

import csv
import gzip
from collections import Counter
from pathlib import Path


ROOT = (Path(__file__).resolve().parents[2] / '01_ecoli')

IN_FILE = (
    ROOT
    / "08_recurrent_pauses"
    / "Ecoli_4profile_support_ge2.pauses.tsv.gz"
)

ANN = (
    ROOT
    / "00_reference"
    / "annotation"
)

TES_FILE = (
    ANN
    / "Conway2014_intrinsic_terminators_NC_000913.3.tsv"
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
    / "Ecoli_4profile_support_ge2.nonterminator_pauses.tsv.gz"
)

SUMMARY_FILE = (
    OUT_DIR
    / "terminator_filter_summary.tsv"
)


CHROM = "NC_000913.3"
GENOME_LENGTH = 4_641_652

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Load final intrinsic TES
# ============================================================

def load_terminators():

    if not TES_FILE.is_file():
        raise RuntimeError(
            f"Missing TES file: {TES_FILE}"
        )

    terminators = []

    with TES_FILE.open() as handle:

        reader = csv.DictReader(
            handle,
            delimiter="\t",
        )

        for row in reader:

            if row["chrom"] != CHROM:
                raise RuntimeError(
                    f"Unexpected chromosome: "
                    f"{row['chrom']}"
                )

            pos = int(
                row["position_1based"]
            )

            strand = row["strand"]

            if not (
                1 <= pos <= GENOME_LENGTH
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

            terminators.append(
                (
                    pos,
                    strand,
                )
            )

    if len(
        terminators
    ) != len(
        set(terminators)
    ):
        raise RuntimeError(
            "Duplicate TES position+strand"
        )

    return terminators


# ============================================================
# Reconstruct 5-nt mask and offset lookup
# ============================================================

def build_mask_from_tes(
    terminators,
):

    mask = set()

    distance_lookup = {}

    for tes, strand in terminators:

        for distance in range(5):

            if strand == "+":
                raw_pos = (
                    tes + distance
                )
            else:
                raw_pos = (
                    tes - distance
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
# Load Step 11c mask independently
# ============================================================

def load_mask_file():

    if not MASK_FILE.is_file():
        raise RuntimeError(
            f"Missing terminator mask: "
            f"{MASK_FILE}"
        )

    mask = set()

    with MASK_FILE.open() as handle:

        reader = csv.DictReader(
            handle,
            delimiter="\t",
        )

        for row in reader:

            if row["chrom"] != CHROM:
                raise RuntimeError(
                    f"Unexpected mask chromosome: "
                    f"{row['chrom']}"
                )

            pos = int(
                row["position_1based"]
            )

            strand = row["strand"]

            if not (
                1 <= pos <= GENOME_LENGTH
            ):
                raise RuntimeError(
                    f"Invalid mask position: "
                    f"{pos}"
                )

            if strand not in {
                "+",
                "-",
            }:
                raise RuntimeError(
                    f"Invalid mask strand: "
                    f"{strand}"
                )

            key = (
                pos,
                strand,
            )

            if key in mask:
                raise RuntimeError(
                    f"Duplicate mask key: "
                    f"{key}"
                )

            mask.add(
                key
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
        "05_zanting - E. coli"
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
        "  support >=2/4"
    )

    print()


    if not IN_FILE.is_file():
        raise RuntimeError(
            f"Missing recurrent pause file: "
            f"{IN_FILE}"
        )


    # --------------------------------------------------------
    # Load and validate terminator annotation
    # --------------------------------------------------------

    terminators = (
        load_terminators()
    )

    (
        reconstructed_mask,
        distance_lookup,
    ) = build_mask_from_tes(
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
            "Step 11c terminator mask does not "
            "match mask reconstructed from TES"
        )


    print(
        "Intrinsic TES:",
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
        str(OUT_FILE)
        + ".tmp"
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

    input_with_larson = 0
    removed_with_larson = 0
    kept_with_larson = 0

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
                "Input recurrent pause file "
                "has no header"
            )


        required = {
            "chrom",
            "position_1based",
            "strand",
            "support",
            "bao_support",
            "larson_present",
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

            larson_present = int(
                row["larson_present"]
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
                4,
            }:
                raise RuntimeError(
                    "Input contains pause with "
                    f"support={support}; "
                    "expected support >=2/4"
                )


            if larson_present not in {
                0,
                1,
            }:
                raise RuntimeError(
                    "Invalid larson_present: "
                    f"{larson_present}"
                )


            key = (
                pos,
                strand,
            )


            if key in seen_keys:
                raise RuntimeError(
                    f"Duplicate recurrent pause "
                    f"key: {key}"
                )

            seen_keys.add(
                key
            )


            input_support[
                support
            ] += 1


            if larson_present == 1:
                input_with_larson += 1


            if key in file_mask:

                removed_n += 1

                removed_support[
                    support
                ] += 1

                removed_by_offset[
                    distance_lookup[key]
                ] += 1

                if larson_present == 1:
                    removed_with_larson += 1

                continue


            writer.writerow(
                row
            )

            kept_n += 1

            kept_support[
                support
            ] += 1

            if larson_present == 1:
                kept_with_larson += 1


    if (
        input_n
        != removed_n
        + kept_n
    ):
        raise RuntimeError(
            "Count conservation failed"
        )


    for support in [
        2,
        3,
        4,
    ]:

        if (
            input_support[support]
            !=
            removed_support[support]
            +
            kept_support[support]
        ):
            raise RuntimeError(
                "Support-specific count "
                f"conservation failed for "
                f"support={support}"
            )


    if (
        input_with_larson
        !=
        removed_with_larson
        +
        kept_with_larson
    ):
        raise RuntimeError(
            "Larson-support count "
            "conservation failed"
        )


    tmp_out.replace(
        OUT_FILE
    )


    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    removed_percent = (
        100.0
        * removed_n
        / input_n
        if input_n
        else 0.0
    )


    summary = [
        (
            "input_recurrent_pauses",
            input_n,
        ),
        (
            "terminator_associated_removed",
            removed_n,
        ),
        (
            "remaining_nonterminator_pauses",
            kept_n,
        ),
        (
            "removed_percent",
            f"{removed_percent:.4f}",
        ),

        (
            "input_support_2",
            input_support[2],
        ),
        (
            "removed_support_2",
            removed_support[2],
        ),
        (
            "remaining_support_2",
            kept_support[2],
        ),

        (
            "input_support_3",
            input_support[3],
        ),
        (
            "removed_support_3",
            removed_support[3],
        ),
        (
            "remaining_support_3",
            kept_support[3],
        ),

        (
            "input_support_4",
            input_support[4],
        ),
        (
            "removed_support_4",
            removed_support[4],
        ),
        (
            "remaining_support_4",
            kept_support[4],
        ),

        (
            "input_with_Larson_support",
            input_with_larson,
        ),
        (
            "removed_with_Larson_support",
            removed_with_larson,
        ),
        (
            "remaining_with_Larson_support",
            kept_with_larson,
        ),

        (
            "removed_offset_0",
            removed_by_offset[0],
        ),
        (
            "removed_offset_1",
            removed_by_offset[1],
        ),
        (
            "removed_offset_2",
            removed_by_offset[2],
        ),
        (
            "removed_offset_3",
            removed_by_offset[3],
        ),
        (
            "removed_offset_4",
            removed_by_offset[4],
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
        "Input recurrent pauses:",
        input_n,
    )

    print(
        "Terminator-associated removed:",
        removed_n,
    )

    print(
        "Remaining non-terminator pauses:",
        kept_n,
    )

    print(
        "Removed percent:",
        f"{removed_percent:.4f}%",
    )

    print()


    print(
        "===== By support ====="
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
            "removed=",
            removed_support[support],
            "remaining=",
            kept_support[support],
        )


    print()

    print(
        "===== By terminator offset ====="
    )

    for offset in range(5):

        print(
            f"offset {offset}:",
            removed_by_offset[offset],
        )


    print()

    print(
        "Input with Larson support:",
        input_with_larson,
    )

    print(
        "Removed with Larson support:",
        removed_with_larson,
    )

    print(
        "Remaining with Larson support:",
        kept_with_larson,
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
        "STEP 11d PASS"
    )

    print(
        "Final recurrent non-terminator "
        "pause set generated."
    )


if __name__ == "__main__":
    main()
