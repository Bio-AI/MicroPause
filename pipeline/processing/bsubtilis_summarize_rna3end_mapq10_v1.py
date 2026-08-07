#!/usr/bin/env python3

import csv
import os
import sys
from pathlib import Path


PROJECT = Path("/data/szhao_data/03_Bacterial/species/bsubtilis")
OUTDIR = PROJECT / "signals" / "rna3end_counts_mapq10_v1"
SAMPLES = ["SRR1232437", "SRR10987372", "SRR10987373", "SRR10987374"]
SUMMARY = OUTDIR / "bsubtilis_rna3end_mapq10_qc_summary.tsv"


def main():
    if SUMMARY.exists():
        sys.exit("Refusing to overwrite existing summary: " + str(SUMMARY))

    rows = []
    fieldnames = None
    for sample in SAMPLES:
        path = OUTDIR / (sample + ".rna3end.mapq10.qc.tsv")
        if not path.is_file():
            sys.exit("Missing per-sample QC: " + str(path))
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            sample_rows = list(reader)
        if len(sample_rows) != 1 or sample_rows[0]["sample"] != sample:
            sys.exit("Malformed per-sample QC: " + str(path))
        if sample_rows[0].get("status") != "PASS":
            sys.exit("Non-PASS per-sample QC: " + str(path))
        if int(sample_rows[0]["counts_sum"]) != int(sample_rows[0]["primary_mapped_mapq10_reads"]):
            sys.exit("Count reconciliation failure: " + str(path))
        rows.append(sample_rows[0])
        if fieldnames is None:
            fieldnames = reader.fieldnames

    temporary = Path(str(SUMMARY) + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, SUMMARY)
    print("summary=" + str(SUMMARY))
    print("samples=" + str(len(rows)))
    print("status=PASS")


if __name__ == "__main__":
    main()
