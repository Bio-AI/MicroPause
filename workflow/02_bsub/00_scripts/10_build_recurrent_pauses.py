#!/usr/bin/env python
# Required Conda environment: ruiyan
#SBATCH --job-name=bsub_recurrent_pauses
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=workflow/02_bsub/00_logs/10_build_recurrent_pauses_%j.log
#SBATCH --open-mode=truncate

import sys
sys.dont_write_bytecode = True

import csv
import gzip
from collections import Counter
from pathlib import Path


# ============================================================
# 05_zanting - B. subtilis
# Step 10: three-replicate recurrent pause integration
#
# Definition:
#   exact genomic coordinate
#   + exact transcription strand
#
# Main recurrent pause set:
#   support >= 2 of 3 WT replicates
#
# IMPORTANT:
#   This step does NOT perform terminator filtering.
# ============================================================


ROOT = (Path(__file__).resolve().parents[2] / '02_bsub')

IN_DIR = ROOT / "07_pause_calling"
OUT_DIR = ROOT / "08_recurrent_pauses"

CHROM = "NC_000964.3"
GENOME_LENGTH = 4_215_606


SAMPLES = [
    "SRR10987372",
    "SRR10987373",
    "SRR10987374",
]


EXPECTED_SAMPLE_COUNTS = {
    "SRR10987372": 35600,
    "SRR10987373": 40205,
    "SRR10987374": 34654,
}


ALL_SUPPORT_FILE = (
    OUT_DIR
    / "Bsub_3rep_all_support.tsv.gz"
)

GE2_FILE = (
    OUT_DIR
    / "Bsub_3rep_support_ge2.pauses.tsv.gz"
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

            round_number = int(
                row["round"]
            )

            count = int(
                row["count"]
            )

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


    if (
        len(records)
        != EXPECTED_SAMPLE_COUNTS[sample]
    ):
        raise RuntimeError(
            f"{sample}: expected "
            f"{EXPECTED_SAMPLE_COUNTS[sample]} "
            f"pauses, found {len(records)}"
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


    row = {
        "chrom":
            CHROM,

        "position_1based":
            pos,

        "strand":
            strand,

        "support":
            support,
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
        "05_zanting - B. subtilis"
    )

    print(
        "Step 10: three-replicate "
        "recurrent pause integration"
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
        "support >= 2 of 3 WT replicates"
    )

    print(
        "Terminator filtering: "
        "NOT performed in Step 10"
    )

    print()


    # --------------------------------------------------------
    # Load three independently called pause sets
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
        "three WT replicates:",
        len(sorted_keys),
    )


    # --------------------------------------------------------
    # Clear canonical Step 10 outputs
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


    # --------------------------------------------------------
    # Write:
    #   1. all support 1-3
    #   2. main recurrent support >=2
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
                1, 2, 3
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
    )


    if ge2_count != expected_ge2:
        raise RuntimeError(
            "support>=2 count mismatch"
        )


    # --------------------------------------------------------
    # Write summary
    # --------------------------------------------------------

    summary_rows = [
        (
            "SRR10987372_final_pauses",
            len(
                sample_records[
                    "SRR10987372"
                ]
            ),
        ),

        (
            "SRR10987373_final_pauses",
            len(
                sample_records[
                    "SRR10987373"
                ]
            ),
        ),

        (
            "SRR10987374_final_pauses",
            len(
                sample_records[
                    "SRR10987374"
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
            "support_ge2",
            ge2_count,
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

    print()

    print(
        "============================================================"
    )

    print(
        "Support distribution"
    )

    print(
        "============================================================"
    )


    print(
        "support=1:",
        support_counts[1],
    )

    print(
        "support=2:",
        support_counts[2],
    )

    print(
        "support=3:",
        support_counts[3],
    )


    print()

    print(
        "Main recurrent support>=2:",
        ge2_count,
    )


    print()

    print(
        "============================================================"
    )

    print(
        "Output files"
    )

    print(
        "============================================================"
    )


    for path in [
        ALL_SUPPORT_FILE,
        GE2_FILE,
        SUMMARY_FILE,
    ]:

        if (
            not path.is_file()
            or path.stat().st_size == 0
        ):
            raise RuntimeError(
                f"Missing/empty output: "
                f"{path}"
            )


        print(
            path.name,
            path.stat().st_size,
        )


    print()

    print(
        "STEP 10 PASS"
    )

    print(
        "Three B. subtilis WT replicates integrated."
    )

    print(
        "Main recurrent pause set = support >=2 of 3."
    )

    print(
        "No terminator filtering was performed."
    )


if __name__ == "__main__":
    main()
