#!/usr/bin/env python
# Required Conda environment: ruiyan
#SBATCH --job-name=ecoli_conway_liftover
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=workflow/01_ecoli/00_logs/11b_prepare_conway_liftover_%j.log
#SBATCH --open-mode=truncate

import sys
sys.dont_write_bytecode = True

import csv
import re
from collections import Counter
from pathlib import Path

import openpyxl


# ============================================================
# 05_zanting - E. coli
# Step 11b: prepare Conway 2014 TransTermHP TES liftover
#
# Source coordinates:
#   U00096.2
#
# Target coordinates:
#   NC_000913.3
#
# This step:
#   1. reads Conway Table S3
#   2. selects records explicitly annotated with TransTerm HP
#   3. lifts TES coordinates to NC_000913.3
#
# This step does NOT:
#   - select the final strand-concordant intrinsic TES set
#   - build the 5-nt terminator exclusion mask
#   - filter recurrent pauses
# ============================================================


ROOT = (Path(__file__).resolve().parents[2] / '01_ecoli')

REF = ROOT / "00_reference"
ANN = REF / "annotation"

XLSX = (
    REF
    / "Conway2014_Ecoli_terminators_TableS3.xlsx"
)

PAF = (
    REF
    / "U00096.2_to_NC_000913.3.paf"
)

OUT = (
    ANN
    / "Conway2014_TransTermHP_TES_liftover.tsv"
)


OLD_NAME = "U00096.2"
OLD_LENGTH = 4_639_675

NEW_NAME = "NC_000913.3"
NEW_LENGTH = 4_641_652


# ============================================================
# Load and validate the single whole-genome PAF alignment
# ============================================================

def load_single_paf(path):

    if not path.is_file():
        raise RuntimeError(
            f"Missing PAF: {path}"
        )

    with path.open() as handle:

        rows = [
            line.rstrip("\n").split("\t")
            for line in handle
            if line.strip()
        ]

    if len(rows) != 1:
        raise RuntimeError(
            "Expected exactly 1 PAF record, "
            f"found {len(rows)}"
        )


    f = rows[0]

    qname = f[0]
    qlen = int(f[1])
    qstart = int(f[2])
    qend = int(f[3])

    strand = f[4]

    tname = f[5]
    tlen = int(f[6])
    tstart = int(f[7])
    tend = int(f[8])

    mapq = int(f[11])


    tags = {}

    for item in f[12:]:

        parts = item.split(
            ":",
            2,
        )

        if len(parts) == 3:
            tags[parts[0]] = (
                parts[1],
                parts[2],
            )


    if "cg" not in tags:
        raise RuntimeError(
            "PAF does not contain cg:Z CIGAR tag"
        )

    cigar = tags["cg"][1]


    if qname != OLD_NAME:
        raise RuntimeError(
            f"Unexpected query: {qname}"
        )

    if qlen != OLD_LENGTH:
        raise RuntimeError(
            f"Unexpected old genome length: {qlen}"
        )

    if (
        qstart != 0
        or qend != OLD_LENGTH
    ):
        raise RuntimeError(
            "Old reference is not fully aligned"
        )

    if strand != "+":
        raise RuntimeError(
            "Expected plus-strand alignment, "
            f"got {strand}"
        )

    if tname != NEW_NAME:
        raise RuntimeError(
            f"Unexpected target: {tname}"
        )

    if tlen != NEW_LENGTH:
        raise RuntimeError(
            f"Unexpected new genome length: {tlen}"
        )

    if (
        tstart != 0
        or tend != NEW_LENGTH
    ):
        raise RuntimeError(
            "New reference is not fully aligned"
        )

    if mapq != 60:
        raise RuntimeError(
            f"Unexpected MAPQ: {mapq}"
        )

    return cigar


# ============================================================
# Parse minimap2 cg:Z CIGAR
# ============================================================

def parse_cigar(cigar):

    operations = re.findall(
        r"(\d+)([MIDNSHP=X])",
        cigar,
    )

    reconstructed = "".join(
        n + op
        for n, op in operations
    )

    if reconstructed != cigar:
        raise RuntimeError(
            "Could not completely parse CIGAR"
        )

    return [
        (
            int(length),
            op,
        )
        for length, op in operations
    ]


# ============================================================
# Build query-to-target coordinate segments
#
# Query  = U00096.2
# Target = NC_000913.3
# ============================================================

def build_coordinate_map(operations):

    segments = []

    q = 1
    t = 1

    totals = Counter()


    for length, op in operations:

        totals[op] += length


        if op in {
            "M",
            "=",
            "X",
        }:

            segments.append(
                {
                    "q_start": q,
                    "q_end":
                        q + length - 1,

                    "t_start": t,
                    "t_end":
                        t + length - 1,

                    "op": op,
                }
            )

            q += length
            t += length


        elif op == "I":

            segments.append(
                {
                    "q_start": q,
                    "q_end":
                        q + length - 1,

                    "t_start": None,
                    "t_end": None,

                    "op": op,
                }
            )

            q += length


        elif op in {
            "D",
            "N",
        }:

            t += length


        elif op in {
            "S",
            "H",
            "P",
        }:

            raise RuntimeError(
                "Unexpected CIGAR operation: "
                f"{op}"
            )


        else:

            raise RuntimeError(
                "Unsupported CIGAR operation: "
                f"{op}"
            )


    if q - 1 != OLD_LENGTH:
        raise RuntimeError(
            "CIGAR query consumption = "
            f"{q - 1}, "
            f"expected {OLD_LENGTH}"
        )

    if t - 1 != NEW_LENGTH:
        raise RuntimeError(
            "CIGAR target consumption = "
            f"{t - 1}, "
            f"expected {NEW_LENGTH}"
        )


    return (
        segments,
        totals,
    )


# ============================================================
# Liftover one 1-based U00096.2 coordinate
# ============================================================

def liftover_position(
    old_pos,
    segments,
):

    lo = 0
    hi = len(segments) - 1


    while lo <= hi:

        mid = (
            lo + hi
        ) // 2

        s = segments[mid]


        if old_pos < s["q_start"]:

            hi = mid - 1


        elif old_pos > s["q_end"]:

            lo = mid + 1


        else:

            if s["op"] == "I":

                return (
                    None,
                    "unmapped_query_insertion",
                    s["op"],
                )


            new_pos = (
                s["t_start"]
                + old_pos
                - s["q_start"]
            )


            if s["op"] == "X":

                status = (
                    "mapped_mismatch"
                )

            elif s["op"] == "=":

                status = (
                    "mapped_exact"
                )

            else:

                status = "mapped"


            return (
                new_pos,
                status,
                s["op"],
            )


    raise RuntimeError(
        "Could not locate old coordinate "
        f"{old_pos} in CIGAR"
    )


# ============================================================
# Classify Conway TransTermHP annotation wording
# ============================================================

def classify_note(note):

    low = note.lower()


    if (
        "scored for neg strand"
        in low
    ):

        return (
            "TransTermHP_scored_Neg"
        )


    if (
        "scored for pos strand"
        in low
    ):

        return (
            "TransTermHP_scored_Pos"
        )


    if low.startswith(
        "tes for pos strand by transterm hp"
    ):

        return (
            "TransTermHP_for_Pos"
        )


    return "TransTermHP_confirmed"


# ============================================================
# Main
# ============================================================

def main():

    ANN.mkdir(
        parents=True,
        exist_ok=True,
    )


    if not XLSX.is_file():
        raise RuntimeError(
            f"Missing Conway Table S3: {XLSX}"
        )


    cigar = load_single_paf(
        PAF
    )

    operations = parse_cigar(
        cigar
    )

    (
        segments,
        totals,
    ) = build_coordinate_map(
        operations
    )


    print(
        "============================================================"
    )
    print(
        "05_zanting - E. coli"
    )
    print(
        "Step 11b: Conway TransTermHP TES liftover"
    )
    print(
        "============================================================"
    )

    print(
        "Source reference:",
        OLD_NAME,
    )

    print(
        "Target reference:",
        NEW_NAME,
    )

    print()

    print(
        "CIGAR operations:",
        len(operations),
    )

    print(
        "Operation totals:",
        dict(totals),
    )

    print()


    # --------------------------------------------------------
    # Read Conway Table S3
    # --------------------------------------------------------

    wb = openpyxl.load_workbook(
        XLSX,
        read_only=True,
        data_only=True,
    )


    sheet_name = (
        "table S3 Terminators"
    )


    if sheet_name not in wb.sheetnames:

        raise RuntimeError(
            "Missing expected worksheet: "
            f"{sheet_name}"
        )


    ws = wb[
        sheet_name
    ]


    records = []

    all_tes = 0


    for row_number, row in enumerate(
        ws.iter_rows(
            min_row=3,
            values_only=True,
        ),
        start=3,
    ):

        all_tes += 1


        num = row[0]

        term = row[2]

        strand = str(
            row[3]
        ).strip()


        gene = (
            ""
            if row[4] is None
            else str(
                row[4]
            ).strip()
        )


        note = (
            ""
            if row[11] is None
            else str(
                row[11]
            ).strip()
        )


        # Fixed selection rule:
        # retain only Table S3 entries whose annotation
        # explicitly contains "TransTerm HP".

        if (
            "transterm hp"
            not in note.lower()
        ):
            continue


        m = re.fullmatch(
            r"T-(\d+)",
            str(term).strip(),
        )


        if not m:

            raise RuntimeError(
                "Invalid Term at Excel row "
                f"{row_number}: {term}"
            )


        old_pos = int(
            m.group(1)
        )


        if strand not in {
            "+",
            "-",
        }:

            raise RuntimeError(
                "Invalid strand at row "
                f"{row_number}: "
                f"{strand}"
            )


        (
            new_pos,
            status,
            cigar_op,
        ) = liftover_position(
            old_pos,
            segments,
        )


        note_class = (
            classify_note(
                note
            )
        )


        records.append(
            {
                "excel_row":
                    row_number,

                "num":
                    num,

                "gene":
                    gene,

                "strand":
                    strand,

                "old_reference":
                    OLD_NAME,

                "old_position_1based":
                    old_pos,

                "new_reference":
                    NEW_NAME,

                "new_position_1based":
                    new_pos,

                "liftover_status":
                    status,

                "cigar_op":
                    cigar_op,

                "transterm_note_class":
                    note_class,

                "original_note":
                    note,
            }
        )


    wb.close()


    records.sort(
        key=lambda x: (
            x[
                "old_position_1based"
            ],
            x["strand"],
        )
    )


    # --------------------------------------------------------
    # Write atomically
    # --------------------------------------------------------

    tmp = Path(
        str(OUT)
        + ".tmp"
    )


    fields = [
        "excel_row",
        "num",
        "gene",
        "strand",
        "old_reference",
        "old_position_1based",
        "new_reference",
        "new_position_1based",
        "liftover_status",
        "cigar_op",
        "transterm_note_class",
        "original_note",
    ]


    with tmp.open(
        "w",
        newline="",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            delimiter="\t",
            lineterminator="\n",
        )

        writer.writeheader()

        writer.writerows(
            records
        )


    if not tmp.is_file():
        raise RuntimeError(
            "Temporary output missing"
        )


    tmp.replace(
        OUT
    )


    # --------------------------------------------------------
    # Descriptive QC
    # --------------------------------------------------------

    status_counts = Counter(
        r["liftover_status"]
        for r in records
    )


    note_counts = Counter(
        r["transterm_note_class"]
        for r in records
    )


    unmapped = [
        r
        for r in records
        if not r[
            "liftover_status"
        ].startswith("mapped")
    ]


    print(
        "All TES rows:",
        all_tes,
    )

    print(
        "Explicit TransTermHP rows:",
        len(records),
    )

    print()


    print(
        "===== Liftover status ====="
    )

    for key in sorted(
        status_counts
    ):

        print(
            key,
            status_counts[key],
        )


    print()

    print(
        "===== TransTermHP note classes ====="
    )

    for key in sorted(
        note_counts
    ):

        print(
            key,
            note_counts[key],
        )


    print()

    print(
        "Unmapped TES:",
        len(unmapped),
    )


    if unmapped:

        for r in unmapped:

            print(
                r["gene"],
                r["strand"],
                r[
                    "old_position_1based"
                ],
                r[
                    "liftover_status"
                ],
            )


    print()

    print(
        "Output:",
        OUT,
    )

    print(
        "Output rows:",
        len(records),
    )

    print()

    print(
        "STEP 11b PASS"
    )

    print(
        "No pause sites were filtered "
        "in this step."
    )


if __name__ == "__main__":
    main()
