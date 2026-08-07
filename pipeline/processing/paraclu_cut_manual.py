#!/usr/bin/env python3

import argparse
from collections import defaultdict

parser = argparse.ArgumentParser()
parser.add_argument("-l", type=int, default=200, help="maximum cluster length")
parser.add_argument("-d", type=float, default=2.0, help="minimum density increase")
parser.add_argument("raw")
args = parser.parse_args()

clusters = []

with open(args.raw) as f:
    for line in f:
        if not line.strip() or line.startswith("#"):
            continue

        x = line.rstrip("\n").split()
        if len(x) < 8:
            continue

        chrom = x[0]
        strand = x[1]
        start = int(x[2])
        end = int(x[3])
        sites = int(x[4])
        total = float(x[5])
        min_d = float(x[6])
        max_d = float(x[7])
        length = end - start

        clusters.append({
            "fields": x[:8],
            "chrom": chrom,
            "strand": strand,
            "start": start,
            "end": end,
            "sites": sites,
            "total": total,
            "min_d": min_d,
            "max_d": max_d,
            "length": length
        })

# 1. Remove single-position clusters
clusters = [c for c in clusters if c["sites"] > 1]

# 2. Remove clusters longer than -l
clusters = [c for c in clusters if c["length"] <= args.l]

groups = defaultdict(list)
for c in clusters:
    groups[(c["chrom"], c["strand"])].append(c)

# 3. Remove clusters with max density / baseline density < -d
step3 = []

for key, cs in groups.items():
    for c in cs:
        containers = [
            o for o in cs
            if o["start"] <= c["start"] and o["end"] >= c["end"]
        ]
        outermost = max(containers, key=lambda o: o["length"])
        baseline = outermost["min_d"]

        if baseline > 0 and c["max_d"] / baseline >= args.d:
            step3.append(c)

groups = defaultdict(list)
for c in step3:
    groups[(c["chrom"], c["strand"])].append(c)

# 4. Remove any cluster contained in a larger cluster
final = []

for key, cs in groups.items():
    for c in cs:
        contained = False
        for o in cs:
            if o is c:
                continue
            if o["start"] <= c["start"] and o["end"] >= c["end"] and o["length"] > c["length"]:
                contained = True
                break
        if not contained:
            final.append(c)

final.sort(key=lambda c: (c["chrom"], c["strand"], c["start"], c["end"]))

for c in final:
    print("\t".join(c["fields"]))
