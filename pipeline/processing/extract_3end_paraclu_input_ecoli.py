#!/usr/bin/env python3

import sys
import re
import subprocess
from collections import Counter

if len(sys.argv) < 3:
    sys.exit("Usage: extract_3end_paraclu_input_ecoli.py input.bam output.tsv [MAPQ]")

bam = sys.argv[1]
out = sys.argv[2]
mapq = sys.argv[3] if len(sys.argv) >= 4 else "10"

cigar_re = re.compile(r"(\d+)([MIDNSHP=X])")

def ref_length_from_cigar(cigar):
    ref_len = 0
    for n, op in cigar_re.findall(cigar):
        n = int(n)
        if op in ("M", "D", "N", "=", "X"):
            ref_len += n
    return ref_len

counts = Counter()

cmd = ["samtools", "view", "-F", "2308", "-q", str(mapq), bam]

with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as p:
    for line in p.stdout:
        fields = line.rstrip("\n").split("\t")
        if len(fields) < 6:
            continue

        flag = int(fields[1])
        chrom = fields[2]
        start_1based = int(fields[3])
        cigar = fields[5]

        if cigar == "*":
            continue

        ref_len = ref_length_from_cigar(cigar)
        if ref_len <= 0:
            continue

        end_1based = start_1based + ref_len - 1

        # 当前项目使用的链向校正规则：
        # BAM + strand read  -> RNA - strand，RNA 3′ end 用 start
        # BAM - strand read  -> RNA + strand，RNA 3′ end 用 end
        if flag & 16:
            rna_strand = "+"
            pos = end_1based
        else:
            rna_strand = "-"
            pos = start_1based

        counts[(chrom, rna_strand, pos)] += 1

ret = p.wait()
if ret != 0:
    sys.exit(f"samtools view failed: {bam}")

with open(out, "w") as f:
    for chrom, strand, pos in sorted(counts):
        f.write(f"{chrom}\t{strand}\t{pos}\t{counts[(chrom, strand, pos)]}\n")
