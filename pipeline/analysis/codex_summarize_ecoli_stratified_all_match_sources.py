#!/usr/bin/env python3

import csv
from collections import Counter
from pathlib import Path


OUTDIR = Path("/data/szhao_data/03_Bacterial/results/model_input/shared_summit_201bp_stratified_all_negative_v1")

counts = Counter()
context_counts = Counter()
with open(OUTDIR / "ecoli_shared_summit_negative201_matched.tsv") as handle:
    for row in csv.DictReader(handle, delimiter="\t"):
        counts[row["match_source"]] += 1
        context_counts[(row["genomic_context"], row["match_source"])] += 1

print("match_source\tcount")
for key, value in sorted(counts.items(), key=lambda item: -item[1])[:30]:
    print(f"{key}\t{value}")

print("\nby_context_top")
for context in ["gene_body", "antisense_gene_body", "intergenic_unannotated"]:
    print(f"## {context}")
    subset = [(k[1], v) for k, v in context_counts.items() if k[0] == context]
    for key, value in sorted(subset, key=lambda item: -item[1])[:10]:
        print(f"{key}\t{value}")
