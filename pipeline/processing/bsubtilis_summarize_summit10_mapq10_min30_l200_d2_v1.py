#!/usr/bin/env python3

import csv
import os
import sys
from pathlib import Path


PROJECT = Path("/data/szhao_data/03_Bacterial/species/bsubtilis")
OUTBASE = PROJECT / "results" / "summit10_mapq10_min30_l200_d2_v1"
QCDIR = OUTBASE / "per_sample_qc"
SUMMARY_DIR = OUTBASE / "summary"
SUMMARY = SUMMARY_DIR / "bsubtilis_summit10_mapq10_min30_l200_d2_summary.tsv"
SAMPLES = ["SRR1232437", "SRR10987372", "SRR10987373", "SRR10987374"]


def main():
    if SUMMARY.exists():
        sys.exit("Refusing to overwrite existing summary: " + str(SUMMARY))

    rows = []
    fieldnames = None
    for sample in SAMPLES:
        path = QCDIR / (sample + ".summit10.mapq10.min30.l200.d2.qc.tsv")
        if not path.is_file():
            sys.exit("Missing per-sample QC: " + str(path))
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            sample_rows = list(reader)
        if len(sample_rows) != 1 or sample_rows[0].get("sample") != sample:
            sys.exit("Malformed per-sample QC: " + str(path))
        if sample_rows[0].get("status") != "PASS":
            sys.exit("Non-PASS per-sample QC: " + str(path))
        if sample_rows[0]["l200_d2_clusters"] != sample_rows[0]["summit10_records"]:
            sys.exit("Cluster-to-summit mismatch: " + str(path))
        rows.append(sample_rows[0])
        if fieldnames is None:
            fieldnames = reader.fieldnames

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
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
