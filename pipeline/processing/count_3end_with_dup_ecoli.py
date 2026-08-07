#!/usr/bin/env python3
"""
count_3end_with_dup_ecoli.py

对一个已经过 samtools markdup 标记的 BAM，按项目正式使用的
RNA-strand-corrected 3' end 坐标规则（与 extract_3end_paraclu_input_ecoli.py
完全一致）逐 read 归类，输出每个 (chrom, rna_strand, pos) 位点的
总 read 数与被标记为 duplicate 的 read 数。

链向校正规则（复制自 extract_3end_paraclu_input_ecoli.py，不得改动）：
  BAM + strand read (flag 无 16) -> RNA - strand，位置取 read 的 start（BAM 5'端）
  BAM - strand read (flag 有 16) -> RNA + strand，位置取 read 的 end（BAM 5'端，
      因为反向读段的 5' 端对应参考基因组坐标里较大的那一端）

duplicate 判定：读取 SAM flag 第 0x400 (1024) 位（samtools markdup 标记位）。

用法：count_3end_with_dup_ecoli.py input.markdup.bam output.tsv [MAPQ]
输出列：chrom  strand  pos  total_reads  dup_reads
"""

import sys
import re
import subprocess
from collections import defaultdict

if len(sys.argv) < 3:
    sys.exit("Usage: count_3end_with_dup_ecoli.py input.markdup.bam output.tsv [MAPQ]")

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


# key: (chrom, rna_strand, pos) -> [total, dup]
counts = defaultdict(lambda: [0, 0])

# 注意：与 extract_3end_paraclu_input_ecoli.py 保持一致的 -F 2308（排除
# unmapped/secondary/supplementary），MAPQ 阈值一致；不排除 duplicate（flag
# 1024），因为这正是我们要统计的对象。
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

        if flag & 16:
            rna_strand = "+"
            pos = end_1based
        else:
            rna_strand = "-"
            pos = start_1based

        is_dup = 1 if (flag & 1024) else 0
        key = (chrom, rna_strand, pos)
        counts[key][0] += 1
        counts[key][1] += is_dup

ret = p.wait()
if ret != 0:
    sys.exit(f"samtools view failed: {bam}")

with open(out, "w") as f:
    f.write("chrom\tstrand\tpos\ttotal_reads\tdup_reads\n")
    for (chrom, strand, pos) in sorted(counts):
        total, dup = counts[(chrom, strand, pos)]
        f.write(f"{chrom}\t{strand}\t{pos}\t{total}\t{dup}\n")
