#!/usr/bin/env python
# Required Conda environment: ruiyan
#SBATCH --job-name=bsub_call_pauses
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=workflow/02_bsub/00_logs/09_call_pauses_%j.log
#SBATCH --open-mode=truncate

import csv
import gzip
import math
from pathlib import Path

import numpy as np


# ============================================================
# 05_zanting - B. subtilis
# Step 09: independent pause calling for three WT replicates
#
# IMPORTANT:
#   This script ONLY calls pauses independently in each profile.
#   It does NOT perform cross-profile integration.
#
# Cross-profile exact-coordinate / exact-strand support
# will be performed separately in Step 10.
# ============================================================


ROOT = (Path(__file__).resolve().parents[2] / '02_bsub')

IN_DIR = ROOT / "06_3prime_ends"
OUT_DIR = ROOT / "07_pause_calling"
ANN_DIR = ROOT / "00_reference" / "annotation"

HARD_MASK_FILE = (
    ANN_DIR / "rRNA_tRNA_exclusion.bed"
)

SMALL_RNA_FILE = (
    ANN_DIR
    / "small_stable_RNA_3prime_exclusion.tsv"
)

THREEPRIME_SUMMARY = (
    IN_DIR / "3prime_end_summary.tsv"
)


CHROM = "NC_000964.3"
GENOME_LENGTH = 4_215_606

LEFT = 100
RIGHT = 99
WINDOW = LEFT + RIGHT + 1

N_ROUNDS = 4

# Bao original:
# length(Reads_NoZeros) > 20
MIN_NONZERO_BACKGROUND = 20

# Bao original:
# mean(Reads_NoZeros) + 4 * sd(Reads_NoZeros)
Z = 4.0


SAMPLES = [
    "SRR10987372",
    "SRR10987373",
    "SRR10987374",
]


OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Load Step 07 expected read counts
# ============================================================

def load_expected_read_counts(path):

    if not path.is_file():
        raise RuntimeError(
            f"Missing 3prime summary: {path}"
        )

    result = {}

    with path.open() as handle:

        reader = csv.DictReader(
            handle,
            delimiter="\t",
        )

        for row in reader:

            sample = row["sample"]

            if sample in result:
                raise RuntimeError(
                    f"Duplicate sample in summary: "
                    f"{sample}"
                )

            result[sample] = int(
                row["counted_3prime_ends"]
            )

    if set(result) != set(SAMPLES):
        raise RuntimeError(
            "3prime summary sample set mismatch. "
            f"Expected={sorted(SAMPLES)}, "
            f"found={sorted(result)}"
        )

    return result


# ============================================================
# Load strand-independent whole-region rRNA/tRNA hard mask
#
# Input BED:
#   0-based, half-open
# ============================================================

def load_hard_mask(path):

    if not path.is_file():
        raise RuntimeError(
            f"Missing hard-mask file: {path}"
        )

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
                    f"Invalid BED line: "
                    f"{line.rstrip()}"
                )

            chrom = fields[0]
            start = int(fields[1])
            end = int(fields[2])

            if chrom != CHROM:
                raise RuntimeError(
                    f"Unexpected chromosome "
                    f"in hard mask: {chrom}"
                )

            if not (
                0 <= start < end
                <= GENOME_LENGTH
            ):
                raise RuntimeError(
                    f"Invalid BED interval: "
                    f"{line.rstrip()}"
                )

            mask[start:end] = True
            intervals += 1

    return mask, intervals


# ============================================================
# Load strand-specific exact small/stable RNA 3' ends
# ============================================================

def load_small_rna_ends(path):

    if not path.is_file():
        raise RuntimeError(
            f"Missing small-RNA mask: {path}"
        )

    result = set()

    with path.open() as handle:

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
                    f"Invalid small-RNA "
                    f"coordinate: {pos}"
                )

            if strand not in {"+", "-"}:
                raise RuntimeError(
                    f"Invalid strand: {strand}"
                )

            key = (
                pos,
                strand,
            )

            if key in result:
                raise RuntimeError(
                    "Duplicate small-RNA "
                    f"3prime coordinate: {key}"
                )

            result.add(key)

    return result


# ============================================================
# Load sparse Step 07 table into two genome-length arrays
# ============================================================

def load_3prime_counts(path):

    if not path.is_file():
        raise RuntimeError(
            f"Missing 3prime count file: "
            f"{path}"
        )

    arrays = {
        "+": np.zeros(
            GENOME_LENGTH,
            dtype=np.int64,
        ),
        "-": np.zeros(
            GENOME_LENGTH,
            dtype=np.int64,
        ),
    }

    with gzip.open(
        path,
        "rt",
    ) as handle:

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

            strand = row[
                "transcription_strand"
            ]

            count = int(
                row["count"]
            )

            if strand not in arrays:
                raise RuntimeError(
                    f"Unexpected strand: "
                    f"{strand}"
                )

            if not (
                1 <= pos <= GENOME_LENGTH
            ):
                raise RuntimeError(
                    f"Coordinate outside "
                    f"genome: {pos}"
                )

            if count <= 0:
                raise RuntimeError(
                    f"Non-positive 3prime "
                    f"count: {count}"
                )

            idx = pos - 1

            if arrays[strand][idx] != 0:
                raise RuntimeError(
                    "Duplicate strand-position: "
                    f"{pos} {strand}"
                )

            arrays[strand][idx] = count

    return arrays


# ============================================================
# Circular 200-nt window:
#
# genomic candidate p:
#   p-100 ... p ... p+99
#
# Only positions with count > 0 contribute to:
#   n
#   mean
#   sample SD
# ============================================================

def circular_window_stats(x):

    extended = np.concatenate(
        (
            x[-LEFT:],
            x,
            x[:RIGHT],
        )
    )

    nonzero = (
        extended > 0
    ).astype(np.int64)

    prefix_n = np.empty(
        len(extended) + 1,
        dtype=np.int64,
    )

    prefix_n[0] = 0

    np.cumsum(
        nonzero,
        out=prefix_n[1:],
    )

    extended_float = (
        extended.astype(np.float64)
    )

    prefix_sum = np.empty(
        len(extended) + 1,
        dtype=np.float64,
    )

    prefix_sum[0] = 0.0

    np.cumsum(
        extended_float,
        out=prefix_sum[1:],
    )

    squared = (
        extended_float
        * extended_float
    )

    prefix_sq = np.empty(
        len(extended) + 1,
        dtype=np.float64,
    )

    prefix_sq[0] = 0.0

    np.cumsum(
        squared,
        out=prefix_sq[1:],
    )

    n = (
        prefix_n[
            WINDOW:
            WINDOW + GENOME_LENGTH
        ]
        - prefix_n[:GENOME_LENGTH]
    )

    sums = (
        prefix_sum[
            WINDOW:
            WINDOW + GENOME_LENGTH
        ]
        - prefix_sum[:GENOME_LENGTH]
    )

    sumsq = (
        prefix_sq[
            WINDOW:
            WINDOW + GENOME_LENGTH
        ]
        - prefix_sq[:GENOME_LENGTH]
    )

    return (
        n,
        sums,
        sumsq,
    )


# ============================================================
# Internal validation of vectorized window calculations
# ============================================================

def validate_window_statistics(
    x,
    n,
    sums,
    sumsq,
):

    positions = [
        0,
        1,
        50,
        99,
        100,
        GENOME_LENGTH // 2,
        GENOME_LENGTH - 101,
        GENOME_LENGTH - 100,
        GENOME_LENGTH - 2,
        GENOME_LENGTH - 1,
    ]

    for p in positions:

        idx = np.arange(
            p - LEFT,
            p + RIGHT + 1,
            dtype=np.int64,
        ) % GENOME_LENGTH

        values = x[idx]

        values = values[
            values > 0
        ]

        direct_n = len(values)

        direct_sum = float(
            values.sum(
                dtype=np.int64,
            )
        )

        values_float = (
            values.astype(np.float64)
        )

        direct_sumsq = float(
            np.sum(
                values_float
                * values_float
            )
        )

        if int(n[p]) != direct_n:
            raise RuntimeError(
                "Window count QC failed "
                f"at position {p + 1}"
            )

        if not math.isclose(
            float(sums[p]),
            direct_sum,
            rel_tol=0,
            abs_tol=1e-6,
        ):
            raise RuntimeError(
                "Window sum QC failed "
                f"at position {p + 1}"
            )

        if not math.isclose(
            float(sumsq[p]),
            direct_sumsq,
            rel_tol=0,
            abs_tol=1e-6,
        ):
            raise RuntimeError(
                "Window sumsq QC failed "
                f"at position {p + 1}"
            )


# ============================================================
# Four-round pause caller for ONE transcription strand
# ============================================================

def call_one_strand(
    original,
    hard_mask,
    strand,
):

    # Keep original counts intact for reporting.
    work = original.copy()

    # Whole-region rRNA/tRNA hard mask occurs BEFORE
    # sliding-window calculations.
    hard_mask_reads = int(
        work[hard_mask].sum()
    )

    work[hard_mask] = 0

    records = []

    round_counts = []

    for round_number in range(
        1,
        N_ROUNDS + 1,
    ):

        (
            n,
            sums,
            sumsq,
        ) = circular_window_stats(
            work
        )

        validate_window_statistics(
            work,
            n,
            sums,
            sumsq,
        )

        # Bao original:
        #   current signal > 0
        #   number of non-zero positions > 20
        eligible = (
            (work > 0)
            &
            (
                n
                > MIN_NONZERO_BACKGROUND
            )
        )

        candidate_idx = (
            np.flatnonzero(
                eligible
            )
        )

        if len(candidate_idx) == 0:

            round_counts.append(0)

            continue

        nn = n[
            candidate_idx
        ].astype(np.float64)

        ss = sums[
            candidate_idx
        ]

        qq = sumsq[
            candidate_idx
        ]

        means = ss / nn

        # Exact equivalent of R sd():
        #
        # sample variance denominator = n - 1
        variances = (
            qq
            - (ss * ss / nn)
        ) / (nn - 1.0)

        # Guard against tiny negative values caused only
        # by floating-point arithmetic.
        variances = np.maximum(
            variances,
            0.0,
        )

        sds = np.sqrt(
            variances
        )

        critical = (
            means
            + Z * sds
        )

        candidate_counts = (
            work[candidate_idx]
        )

        hit = (
            candidate_counts
            > critical
        )

        peak_idx = (
            candidate_idx[hit]
        )

        peak_critical = (
            critical[hit]
        )

        peak_n = (
            n[peak_idx]
        )

        round_counts.append(
            len(peak_idx)
        )

        for (
            p,
            c,
            bg_n,
        ) in zip(
            peak_idx,
            peak_critical,
            peak_n,
        ):

            count = int(
                original[p]
            )

            records.append(
                {
                    "position_1based":
                        int(p + 1),

                    "strand":
                        strand,

                    "round":
                        round_number,

                    "count":
                        count,

                    "background_nonzero":
                        int(bg_n),

                    "critical_value":
                        float(c),

                    "quality":
                        float(count / c),
                }
            )

        # IMPORTANT:
        # all peaks detected in this round are removed
        # simultaneously only after the round finishes.
        work[peak_idx] = 0

    return (
        records,
        round_counts,
        hard_mask_reads,
    )


# ============================================================
# Write one sample's final pause set
# ============================================================

def write_pause_file(
    path,
    records,
):

    records = sorted(
        records,
        key=lambda r: (
            r["position_1based"],
            r["strand"],
        ),
    )

    with gzip.open(
        path,
        "wt",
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
                "round",
                "count",
                "background_nonzero",
                "critical_value",
                "quality",
            ]
        )

        for r in records:

            writer.writerow(
                [
                    CHROM,
                    r["position_1based"],
                    r["strand"],
                    r["round"],
                    r["count"],
                    r["background_nonzero"],
                    f"{r['critical_value']:.6f}",
                    f"{r['quality']:.6f}",
                ]
            )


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
        "Step 09: independent pause calling"
    )
    print(
        "============================================================"
    )

    print(
        f"Genome: {CHROM}"
    )

    print(
        f"Genome length: "
        f"{GENOME_LENGTH}"
    )

    print(
        f"Window: -{LEFT} ... +{RIGHT} "
        f"({WINDOW} nt)"
    )

    print(
        "Minimum non-zero background "
        f"positions: >{MIN_NONZERO_BACKGROUND}"
    )

    print(
        f"Threshold: mean + "
        f"{Z:g} * sample SD"
    )

    print(
        f"Rounds: {N_ROUNDS}"
    )

    print(
        "Integration: NONE in Step 09"
    )

    print()


    expected_reads = (
        load_expected_read_counts(
            THREEPRIME_SUMMARY
        )
    )


    (
        hard_mask,
        hard_intervals,
    ) = load_hard_mask(
        HARD_MASK_FILE
    )


    small_rna_ends = (
        load_small_rna_ends(
            SMALL_RNA_FILE
        )
    )


    hard_bp = int(
        hard_mask.sum()
    )


    print(
        "Hard-mask intervals:",
        hard_intervals,
    )

    print(
        "Hard-mask genomic bp:",
        hard_bp,
    )

    print(
        "Small/stable RNA "
        "3prime ends:",
        len(small_rna_ends),
    )

    if hard_intervals != 116:
        raise RuntimeError(
            "Expected 116 rRNA/tRNA "
            f"hard-mask intervals; "
            f"found {hard_intervals}"
        )

    if hard_bp != 52_640:
        raise RuntimeError(
            "Expected 52640 hard-mask bp; "
            f"found {hard_bp}"
        )

    if len(small_rna_ends) != 29:
        raise RuntimeError(
            "Expected 29 small/stable RNA "
            f"3prime ends; "
            f"found {len(small_rna_ends)}"
        )

    print()


    # Clear only canonical Step 09 outputs.
    for sample in SAMPLES:

        output_path = (
            OUT_DIR
            / f"{sample}.pauses.tsv.gz"
        )

        if output_path.exists():
            output_path.unlink()

    summary_path = (
        OUT_DIR
        / "pause_calling_summary.tsv"
    )

    if summary_path.exists():
        summary_path.unlink()


    summary_rows = []


    for sample in SAMPLES:

        print(
            "============================================================"
        )

        print(
            "Sample:",
            sample,
        )

        print(
            "============================================================"
        )


        path = (
            IN_DIR
            / f"{sample}.3prime_counts.tsv.gz"
        )


        arrays = (
            load_3prime_counts(
                path
            )
        )


        total_reads = int(
            arrays["+"].sum()
            + arrays["-"].sum()
        )


        if (
            total_reads
            != expected_reads[sample]
        ):

            raise RuntimeError(
                f"{sample}: "
                "3prime count mismatch. "
                f"Loaded={total_reads}, "
                f"expected="
                f"{expected_reads[sample]}"
            )


        print(
            "3prime reads:",
            total_reads,
        )


        all_records = []

        per_round = [
            0
        ] * N_ROUNDS

        hard_mask_reads = 0


        for strand in [
            "+",
            "-",
        ]:

            (
                records,
                round_counts,
                masked_reads,
            ) = call_one_strand(
                arrays[strand],
                hard_mask,
                strand,
            )

            all_records.extend(
                records
            )

            per_round = [
                a + b
                for a, b in zip(
                    per_round,
                    round_counts,
                )
            ]

            hard_mask_reads += (
                masked_reads
            )

            print(
                f"strand {strand}: "
                f"rounds={round_counts}, "
                f"total="
                f"{sum(round_counts)}"
            )


        pre_small = len(
            all_records
        )


        # Exact coordinate + exact transcription strand.
        filtered_records = [
            r
            for r in all_records
            if (
                r["position_1based"],
                r["strand"],
            )
            not in small_rna_ends
        ]


        small_removed = (
            pre_small
            - len(filtered_records)
        )


        print(
            "Hard-mask reads:",
            hard_mask_reads,
        )

        print(
            "Pauses before small-RNA filter:",
            pre_small,
        )

        print(
            "Small-RNA 3prime pauses removed:",
            small_removed,
        )

        print(
            "Final pauses:",
            len(filtered_records),
        )

        print()


        output_path = (
            OUT_DIR
            / f"{sample}.pauses.tsv.gz"
        )


        write_pause_file(
            output_path,
            filtered_records,
        )


        # Basic output integrity.
        if (
            not output_path.is_file()
            or output_path.stat().st_size == 0
        ):
            raise RuntimeError(
                f"Output missing or empty: "
                f"{output_path}"
            )


        summary_rows.append(
            [
                sample,
                total_reads,
                hard_mask_reads,
                total_reads
                - hard_mask_reads,
                *per_round,
                pre_small,
                small_removed,
                len(filtered_records),
            ]
        )


    with summary_path.open(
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
                "sample",
                "3prime_reads",
                "rRNA_tRNA_masked_reads",
                "nonmasked_reads",
                "round1_pauses",
                "round2_pauses",
                "round3_pauses",
                "round4_pauses",
                "pre_smallRNA_pauses",
                "smallRNA_3prime_removed",
                "final_pauses",
            ]
        )

        writer.writerows(
            summary_rows
        )


    print(
        "============================================================"
    )

    print(
        "Pause-calling summary"
    )

    print(
        "============================================================"
    )

    print(
        summary_path.read_text()
    )


    print(
        "Final files:"
    )

    for sample in SAMPLES:

        path = (
            OUT_DIR
            / f"{sample}.pauses.tsv.gz"
        )

        print(
            path.name,
            path.stat().st_size,
        )


    print()
    print(
        "STEP 09 PASS"
    )
    print(
        "Three B. subtilis WT replicates were called independently."
    )
    print(
        "No cross-replicate recurrence "
        "filter was applied in this step."
    )


if __name__ == "__main__":
    main()
