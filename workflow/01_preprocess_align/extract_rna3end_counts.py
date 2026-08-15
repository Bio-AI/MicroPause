#!/usr/bin/env python3
"""Extract MAPQ>=10, RNA-strand-corrected 3-prime end counts from a BAM file."""

import argparse
import gzip
import subprocess
from collections import Counter
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bam', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--qc', required=True, type=Path)
    parser.add_argument('--mapq', type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()
    counts = Counter()
    reads = 0
    command = ['samtools', 'view', '-F', '2308', '-q', str(args.mapq), str(args.bam)]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    assert process.stdout is not None
    for line in process.stdout:
        fields = line.rstrip('\n').split('\t')
        flag = int(fields[1])
        chrom = fields[2]
        start0 = int(fields[3]) - 1
        cigar = fields[5]
        if chrom == '*' or cigar == '*':
            continue
        ref_len = 0
        number = ''
        for char in cigar:
            if char.isdigit():
                number += char
            else:
                length = int(number)
                number = ''
                if char in 'MDN=X':
                    ref_len += length
        if flag & 16:
            strand = '+'
            position0 = start0 + ref_len - 1
        else:
            strand = '-'
            position0 = start0
        counts[(chrom, position0, strand)] += 1
        reads += 1
    if process.wait() != 0:
        raise RuntimeError('samtools view failed')

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, 'wt', newline='') as handle:
        handle.write('chrom\tposition0\tstrand\tcount\n')
        for (chrom, position0, strand), count in sorted(counts.items()):
            handle.write(f'{chrom}\t{position0}\t{strand}\t{count}\n')
    with args.qc.open('w', encoding='utf-8', newline='') as handle:
        handle.write('metric\tvalue\n')
        handle.write(f'input_bam\t{args.bam}\n')
        handle.write(f'mapq_threshold\t{args.mapq}\n')
        handle.write(f'accepted_alignments\t{reads}\n')
        handle.write(f'nonzero_positions\t{len(counts)}\n')


if __name__ == '__main__':
    main()
