#!/usr/bin/env python
# Required Conda environment: ruiyan
#SBATCH --job-name=ecoli_recurrent_pauses
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=workflow/01_ecoli/00_logs/10_build_recurrent_pauses_%j.log
#SBATCH --open-mode=truncate

import sys
sys.dont_write_bytecode = True

import csv
import gzip
from collections import Counter
from pathlib import Path


# ============================================================
# 05_zanting - E. coli
# Step 10: four-profile recurrent pause integration
#
# Definition:
#   same NC_000913.3 genomic coordinate
#   + same transcription strand
#
# Main recurrent-positive candidate set:
#   support >= 2 of 4 profiles
#
# IMPORTANT:
#   This step does NOT perform terminator filtering.
#   Terminator-associated recurrent pauses will be removed
#   separately in Step 11.
# ============================================================


ROOT = (Path(__file__).resolve().parents[2] / '01_ecoli')

IN_DIR = ROOT / "07_pause_calling"
OUT_DIR = ROOT / "08_recurrent_pauses"

CHROM = "NC_000913.3"
GENOME_LENGTH = 4_641_652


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


ALL_SUPPORT_FILE = (
    OUT_DIR
    / "Ecoli_4profile_all_support.tsv.gz"
)

GE2_FILE = (
    OUT_DIR
    / "Ecoli_4profile_support_ge2.pauses.tsv.gz"
)

SUMMARY_FILE = (
    OUT_DIR
    / "recurrent_pause_summary.tsv"
)


EXPECTED_HEADER = [
    "chrom",
    "position_1based",
    "strand",
    "round",
    "count",
    "background_nonzero",
    "critical_value",
    "quality",
]


OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Load one independently called pause file
# ============================================================

def load_pause_file(sample):

    path = (
        IN_DIR
        / f"{sample}.pauses.tsv.gz"
    )

    if not path.is_file():
        raise RuntimeError(
            f"Missing pause file: {path}"
        )

    records = {}

    with gzip.open(
        path,
        "rt",
    ) as handle:

        reader = csv.DictReader(
            handle,
            delimiter="\t",
        )

        if reader.fieldnames != EXPECTED_HEADER:
            raise RuntimeError(
                f"{sample}: unexpected header.\n"
                f"Expected: {EXPECTED_HEADER}\n"
                f"Found:    {reader.fieldnames}"
            )

        for row in reader:

            chrom = row["chrom"]

            pos = int(
                row["position_1based"]
            )

            strand = row["strand"]
            round_number = int(row["round"])
            count = int(row["count"])

            background_nonzero = int(
                row["background_nonzero"]
            )

            critical_value = float(
                row["critical_value"]
            )

            quality = float(
                row["quality"]
            )


            if chrom != CHROM:
                raise RuntimeError(
                    f"{sample}: unexpected "
                    f"chromosome {chrom}"
                )

            if not (
                1 <= pos <= GENOME_LENGTH
            ):
                raise RuntimeError(
                    f"{sample}: invalid "
                    f"coordinate {pos}"
                )

            if strand not in {"+", "-"}:
                raise RuntimeError(
                    f"{sample}: invalid "
                    f"strand {strand}"
                )

            if round_number not in {
                1, 2, 3, 4
            }:
                raise RuntimeError(
                    f"{sample}: invalid "
                    f"round {round_number}"
                )

            if count <= 0:
                raise RuntimeError(
                    f"{sample}: invalid "
                    f"count {count}"
                )

            if background_nonzero <= 20:
                raise RuntimeError(
                    f"{sample}: invalid "
                    "background_nonzero "
                    f"{background_nonzero}"
                )

            if critical_value <= 0:
                raise RuntimeError(
                    f"{sample}: invalid "
                    "critical_value "
                    f"{critical_value}"
                )

            if quality <= 1:
                raise RuntimeError(
                    f"{sample}: pause quality "
                    f"must be >1, found {quality}"
                )


            key = (
                pos,
                strand,
            )

            if key in records:
                raise RuntimeError(
                    f"{sample}: duplicate "
                    f"pause key {key}"
                )


            records[key] = {
                "count":
                    count,

                "round":
                    round_number,

                "background_nonzero":
                    background_nonzero,

                "critical_value":
                    critical_value,

                "quality":
                    quality,
            }


    if not records:
        raise RuntimeError(
            f"{sample}: no pauses loaded"
        )

    return records


# ============================================================
# Output columns
# ============================================================

def output_header():

    fields = [
        "chrom",
        "position_1based",
        "strand",
        "support",
        "bao_support",
        "larson_present",
    ]

    for sample in SAMPLES:
        fields.extend(
            [
                f"{sample}_present",
                f"{sample}_count",
                f"{sample}_round",
                f"{sample}_background_nonzero",
                f"{sample}_critical_value",
                f"{sample}_quality",
            ]
        )

    return fields


# ============================================================
# Build one integrated row
# ============================================================

def build_row(
    key,
    sample_records,
):

    pos, strand = key


    present = {
        sample:
            key in sample_records[sample]
        for sample in SAMPLES
    }


    support = sum(
        present.values()
    )


    bao_support = sum(
        present[sample]
        for sample in BAO_SAMPLES
    )


    larson_present = int(
        present[LARSON_SAMPLE]
    )


    row = {
        "chrom":
            CHROM,

        "position_1based":
            pos,

        "strand":
            strand,

        "support":
            support,

        "bao_support":
            bao_support,

        "larson_present":
            larson_present,
    }


    for sample in SAMPLES:

        rec = (
            sample_records[sample]
            .get(key)
        )


        row[
            f"{sample}_present"
        ] = int(
            rec is not None
        )


        if rec is None:

            row[
                f"{sample}_count"
            ] = 0

            row[
                f"{sample}_round"
            ] = 0

            row[
                f"{sample}_background_nonzero"
            ] = 0

            row[
                f"{sample}_critical_value"
            ] = ""

            row[
                f"{sample}_quality"
            ] = ""

        else:

            row[
                f"{sample}_count"
            ] = rec["count"]

            row[
                f"{sample}_round"
            ] = rec["round"]

            row[
                f"{sample}_background_nonzero"
            ] = rec[
                "background_nonzero"
            ]

            row[
                f"{sample}_critical_value"
            ] = (
                f"{rec['critical_value']:.6f}"
            )

            row[
                f"{sample}_quality"
            ] = (
                f"{rec['quality']:.6f}"
            )


    return row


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
        "Step 10: four-profile recurrent pause integration"
    )
    print(
        "============================================================"
    )

    print(
        "Rule: exact genomic coordinate "
        "+ exact transcription strand"
    )

    print(
        "Main recurrent candidate set: "
        "support >= 2 of 4 profiles"
    )

    print(
        "Terminator filtering: "
        "NOT performed in Step 10"
    )

    print()


    # --------------------------------------------------------
    # Load the four independent pause sets
    # --------------------------------------------------------

    sample_records = {}


    for sample in SAMPLES:

        records = load_pause_file(
            sample
        )

        sample_records[
            sample
        ] = records

        print(
            f"{sample}: "
            f"{len(records)} final pauses"
        )


    print()


    # --------------------------------------------------------
    # Build union of exact coordinate + exact strand keys
    # --------------------------------------------------------

    all_keys = set()

    for sample in SAMPLES:

        all_keys.update(
            sample_records[sample]
        )


    sorted_keys = sorted(
        all_keys,
        key=lambda x: (
            x[0],
            x[1],
        ),
    )


    print(
        "Unique pause keys across "
        "all four profiles:",
        len(sorted_keys),
    )


    # --------------------------------------------------------
    # Descriptive Bao 3/3 intersection
    #
    # Reported for comparison with the previous Bao-only
    # analysis. This value is calculated from the data and
    # does not affect the new four-profile recurrent-pause
    # definition.
    # --------------------------------------------------------

    bao_3of3 = (
        set(
            sample_records[
                BAO_SAMPLES[0]
            ]
        )
        &
        set(
            sample_records[
                BAO_SAMPLES[1]
            ]
        )
        &
        set(
            sample_records[
                BAO_SAMPLES[2]
            ]
        )
    )


    print(
        "Bao exact-coordinate "
        "exact-strand 3/3:",
        len(bao_3of3),
    )

    print()


    # --------------------------------------------------------
    # Clear only canonical Step 10 outputs
    # --------------------------------------------------------

    for path in [
        ALL_SUPPORT_FILE,
        GE2_FILE,
        SUMMARY_FILE,
    ]:
        if path.exists():
            path.unlink()


    fields = output_header()

    support_counts = Counter()

    ge2_count = 0

    cross_study_ge2 = 0


    # --------------------------------------------------------
    # Write:
    #   1. all support 1-4
    #   2. main support >=2 candidate set
    # --------------------------------------------------------

    with gzip.open(
        ALL_SUPPORT_FILE,
        "wt",
    ) as all_handle, gzip.open(
        GE2_FILE,
        "wt",
    ) as ge2_handle:

        all_writer = csv.DictWriter(
            all_handle,
            fieldnames=fields,
            delimiter="\t",
            lineterminator="\n",
        )

        ge2_writer = csv.DictWriter(
            ge2_handle,
            fieldnames=fields,
            delimiter="\t",
            lineterminator="\n",
        )


        all_writer.writeheader()
        ge2_writer.writeheader()


        for key in sorted_keys:

            row = build_row(
                key,
                sample_records,
            )

            support = int(
                row["support"]
            )

            if support not in {
                1, 2, 3, 4
            }:
                raise RuntimeError(
                    f"Invalid support: "
                    f"{support}"
                )


            support_counts[
                support
            ] += 1


            all_writer.writerow(
                row
            )


            if support >= 2:

                ge2_writer.writerow(
                    row
                )

                ge2_count += 1


                # At least one Bao profile
                # AND Larson support.
                if (
                    row["bao_support"] >= 1
                    and
                    row["larson_present"] == 1
                ):
                    cross_study_ge2 += 1


    # --------------------------------------------------------
    # QC
    # --------------------------------------------------------

    if (
        sum(
            support_counts.values()
        )
        != len(sorted_keys)
    ):
        raise RuntimeError(
            "Support count conservation failed"
        )


    expected_ge2 = (
        support_counts[2]
        + support_counts[3]
        + support_counts[4]
    )


    if ge2_count != expected_ge2:
        raise RuntimeError(
            "support>=2 count mismatch"
        )


    if not ALL_SUPPORT_FILE.is_file():
        raise RuntimeError(
            "All-support output missing"
        )

    if not GE2_FILE.is_file():
        raise RuntimeError(
            "support>=2 output missing"
        )


    # --------------------------------------------------------
    # Write summary
    # --------------------------------------------------------

    summary_rows = [
        (
            "SRR24324338_final_pauses",
            len(
                sample_records[
                    "SRR24324338"
                ]
            ),
        ),
        (
            "SRR24324339_final_pauses",
            len(
                sample_records[
                    "SRR24324339"
                ]
            ),
        ),
        (
            "SRR24324340_final_pauses",
            len(
                sample_records[
                    "SRR24324340"
                ]
            ),
        ),
        (
            "SRR1232430_final_pauses",
            len(
                sample_records[
                    "SRR1232430"
                ]
            ),
        ),
        (
            "union_unique_pause_keys",
            len(sorted_keys),
        ),
        (
            "support_1",
            support_counts[1],
        ),
        (
            "support_2",
            support_counts[2],
        ),
        (
            "support_3",
            support_counts[3],
        ),
        (
            "support_4",
            support_counts[4],
        ),
        (
            "support_ge2",
            ge2_count,
        ),
        (
            "support_ge2_with_Larson",
            cross_study_ge2,
        ),
        (
            "Bao_exact_3of3",
            len(bao_3of3),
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
            summary_rows
        )


    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print(
        "============================================================"
    )
    print(
        "Support distribution"
    )
    print(
        "============================================================"
    )

    for support in [
        1, 2, 3, 4
    ]:
        print(
            f"support {support}/4:",
            support_counts[support],
        )


    print()

    print(
        "support >=2/4:",
        ge2_count,
    )

    print(
        "support >=2/4 with "
        "Larson support:",
        cross_study_ge2,
    )

    print()


    print(
        "===== Summary ====="
    )

    print(
        SUMMARY_FILE.read_text()
    )


    print(
        "===== Output files ====="
    )

    for path in [
        ALL_SUPPORT_FILE,
        GE2_FILE,
        SUMMARY_FILE,
    ]:

        print(
            path.name,
            path.stat().st_size,
        )


    print()

    print(
        "STEP 10 PASS"
    )

    print(
        "Four-profile exact-coordinate "
        "exact-strand integration completed."
    )

    print(
        "Main recurrent candidate set: "
        "support >=2/4."
    )

    print(
        "Intrinsic terminator filtering "
        "will be performed separately."
    )


if __name__ == "__main__":
    main()
