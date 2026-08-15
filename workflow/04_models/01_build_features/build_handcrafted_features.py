#!/usr/bin/env python3
"""Build the formal 1,827-column handcrafted feature matrix.

The input is a frozen strict500 table. This script never reassigns splits or
filters genomic windows: it preserves the input row order and frozen IDs. It
is shared by the two formal bacterial species.
"""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

try:
    import RNA
except Exception:
    RNA = None


CENTER = 100
NUCS = "ACGT"
POS_REL_RANGE = list(range(-29, 11))
STACK_REL_STARTS = list(range(-11, 2))
KMER_KS = [3, 4, 5]
SHAPE_TYPES = ["MGW", "HelT", "ProT", "Roll", "EP"]
SHAPE_REL_POSITIONS = list(range(-10, 11))
SHAPE_REGIONS = {
    "whole201": (0, 201),
    "upstream100": (0, 100),
    "downstream100": (101, 201),
    "center21": (90, 111),
    "hybrid10": (90, 100),
    "hairpin19": (71, 90),
}
SHAPE_STATS = ["mean", "sd", "min", "max"]

FORMAL_SPECIES = {
    "ecoli": {"scientific_name": "Escherichia coli MG1655", "strict_rows": 69726},
    "bsubtilis": {"scientific_name": "Bacillus subtilis 168", "strict_rows": 44150},
}


# DNA nearest-neighbor stacking/free-energy-like values used as deterministic
# sequence descriptors, not as exact thermodynamic measurements.
DINUC_DG = {
    "AA": -1.00, "TT": -1.00,
    "AT": -0.88,
    "TA": -0.58,
    "CA": -1.45, "TG": -1.45,
    "GT": -1.44, "AC": -1.44,
    "CT": -1.28, "AG": -1.28,
    "GA": -1.30, "TC": -1.30,
    "CG": -2.17,
    "GC": -2.24,
    "GG": -1.84, "CC": -1.84,
}


def clean_seq(seq):
    seq = seq.upper()
    return "".join(base if base in NUCS else "N" for base in seq)


def gc_fraction(seq):
    valid = [base for base in seq if base in NUCS]
    if not valid:
        return 0.0
    return (valid.count("G") + valid.count("C")) / len(valid)


def base_fractions(seq):
    denom = max(1, sum(1 for base in seq if base in NUCS))
    return {base: seq.count(base) / denom for base in NUCS}


def slice_rel(seq, start_rel, end_rel):
    start = CENTER + start_rel
    end = CENTER + end_rel + 1
    if start < 0 or end > len(seq) or start >= end:
        return ""
    return seq[start:end]


def all_kmers(k):
    return ["".join(parts) for parts in itertools.product(NUCS, repeat=k)]


KMER_LISTS = {k: all_kmers(k) for k in KMER_KS}
KMER_INDEX = {k: {mer: i for i, mer in enumerate(KMER_LISTS[k])} for k in KMER_KS}


def kmer_freqs(seq, k):
    out = np.zeros(len(KMER_LISTS[k]), dtype=np.float32)
    denom = len(seq) - k + 1
    if denom <= 0:
        return out
    for i in range(denom):
        mer = seq[i:i + k]
        idx = KMER_INDEX[k].get(mer)
        if idx is not None:
            out[idx] += 1.0
    out /= float(denom)
    return out


def stack_value(dinuc):
    return DINUC_DG.get(dinuc, 0.0)


def stack_summary(seq):
    vals = [stack_value(seq[i:i + 2]) for i in range(max(0, len(seq) - 1))]
    if not vals:
        return [0.0, 0.0, 0.0, 0.0]
    return [sum(vals), sum(vals) / len(vals), min(vals), max(vals)]


def wallace_tm(seq):
    return 2.0 * (seq.count("A") + seq.count("T")) + 4.0 * (seq.count("G") + seq.count("C"))


def purine_fraction(seq):
    denom = max(1, sum(1 for base in seq if base in NUCS))
    return (seq.count("A") + seq.count("G")) / denom


def rna_mfe(dna_seq):
    if RNA is None or not dna_seq:
        return math.nan
    rna_seq = dna_seq.replace("T", "U")
    try:
        _, mfe = RNA.fold(rna_seq)
        return float(mfe)
    except Exception:
        return math.nan


def g4hunter_values(seq):
    values = [0.0] * len(seq)
    i = 0
    while i < len(seq):
        base = seq[i]
        if base not in {"G", "C"}:
            i += 1
            continue
        j = i
        while j < len(seq) and seq[j] == base:
            j += 1
        run_len = j - i
        score = min(run_len, 4)
        if base == "C":
            score = -score
        for pos in range(i, j):
            values[pos] = float(score)
        i = j
    return values


def g4hunter_summary(seq, window=25):
    values = g4hunter_values(seq)
    if not values:
        return [0.0] * 8
    whole_mean = sum(values) / len(values)
    whole_abs_mean = sum(abs(x) for x in values) / len(values)
    if len(values) < window:
        means = [whole_mean]
    else:
        prefix = [0.0]
        for value in values:
            prefix.append(prefix[-1] + value)
        means = [(prefix[i + window] - prefix[i]) / window for i in range(len(values) - window + 1)]
    abs_means = [abs(x) for x in means]
    return [
        max(means),
        min(means),
        max(abs_means),
        sum(abs_means) / len(abs_means),
        sum(1 for x in abs_means if x >= 1.2),
        sum(1 for x in abs_means if x >= 1.2) / len(abs_means),
        whole_mean,
        whole_abs_mean,
    ]


def add_feature(feature_names, feature_groups, name, group):
    feature_names.append(name)
    feature_groups.append(group)


def build_feature_schema():
    names = []
    groups = []

    for name in [
        "seq_len", "frac_A", "frac_C", "frac_G", "frac_T", "gc_whole", "at_whole",
        "gc_upstream100", "gc_downstream100", "gc_center21", "gc_hybrid10",
        "gc_hairpin19", "gc_first50", "gc_last50", "gc_skew_whole",
    ]:
        add_feature(names, groups, name, "GC_composition")

    for k in KMER_KS:
        for mer in KMER_LISTS[k]:
            add_feature(names, groups, f"kmer{k}_{mer}", f"kmer{k}")

    for rel in POS_REL_RANGE:
        for base in NUCS:
            add_feature(names, groups, f"pos_rel_{rel}_{base}", "positional_nucleotide")

    for rel in STACK_REL_STARTS:
        add_feature(names, groups, f"stack_dg_rel_{rel}_{rel + 1}", "stacking_energy")
    for name in [
        "stack_center_sum", "stack_center_mean", "stack_center_min", "stack_center_max",
        "stack_hybrid10_sum", "stack_hybrid10_mean", "stack_hybrid10_min", "stack_hybrid10_max",
    ]:
        add_feature(names, groups, name, "stacking_energy")

    for prefix in ["hybrid10", "hybrid8"]:
        for name in [
            "len", "frac_A", "frac_C", "frac_G", "frac_T", "gc", "purine_frac",
            "wallace_tm", "stack_sum", "stack_mean", "stack_min", "stack_max",
        ]:
            add_feature(names, groups, f"{prefix}_{name}", "RNA_DNA_hybrid_approx")

    for name in [
        "mfe_hairpin_rel_-29_-11", "mfe_hairpin_rel_-40_-1", "mfe_hairpin_rel_-50_-1",
        "mfe_hairpin19_per_nt", "mfe_hairpin40_per_nt", "mfe_hairpin50_per_nt",
    ]:
        add_feature(names, groups, name, "RNA_hairpin_MFE")

    for region in ["whole201", "center101", "upstream100", "downstream100"]:
        for name in [
            "max_score_w25", "min_score_w25", "max_abs_score_w25", "mean_abs_score_w25",
            "n_windows_abs_ge_1p2", "frac_windows_abs_ge_1p2", "whole_mean", "whole_abs_mean",
        ]:
            add_feature(names, groups, f"g4hunter_{region}_{name}", "G4_features_python")

    base_count = len(names)

    for shape in SHAPE_TYPES:
        for rel in SHAPE_REL_POSITIONS:
            add_feature(names, groups, f"dnashape_{shape}_rel_{rel}", "DNA_shape_DNAshapeR")
        for region in SHAPE_REGIONS:
            for stat in SHAPE_STATS:
                add_feature(names, groups, f"dnashape_{shape}_{region}_{stat}", "DNA_shape_DNAshapeR")

    return names, groups, base_count


FEATURE_NAMES, FEATURE_GROUPS, BASE_FEATURE_COUNT = build_feature_schema()


def fill_features(seq, out):
    idx = 0
    seq = clean_seq(seq)
    upstream = seq[:CENTER]
    downstream = seq[CENTER + 1:]
    center21 = slice_rel(seq, -10, 10)
    hybrid10 = slice_rel(seq, -10, -1)
    hybrid8 = slice_rel(seq, -8, -1)
    hairpin19 = slice_rel(seq, -29, -11)
    first50 = seq[:50]
    last50 = seq[-50:]
    fracs = base_fractions(seq)
    gc = gc_fraction(seq)
    gc_skew = (seq.count("G") - seq.count("C")) / max(1, seq.count("G") + seq.count("C"))

    values = [
        len(seq), fracs["A"], fracs["C"], fracs["G"], fracs["T"], gc, 1.0 - gc,
        gc_fraction(upstream), gc_fraction(downstream), gc_fraction(center21), gc_fraction(hybrid10),
        gc_fraction(hairpin19), gc_fraction(first50), gc_fraction(last50), gc_skew,
    ]
    out[idx:idx + len(values)] = values
    idx += len(values)

    for k in KMER_KS:
        freqs = kmer_freqs(seq, k)
        out[idx:idx + len(freqs)] = freqs
        idx += len(freqs)

    for rel in POS_REL_RANGE:
        pos = CENTER + rel
        base_at_pos = seq[pos] if 0 <= pos < len(seq) else "N"
        for base in NUCS:
            out[idx] = 1.0 if base_at_pos == base else 0.0
            idx += 1

    for rel in STACK_REL_STARTS:
        dinuc = slice_rel(seq, rel, rel + 1)
        out[idx] = stack_value(dinuc)
        idx += 1
    for value in stack_summary(center21):
        out[idx] = value
        idx += 1
    for value in stack_summary(hybrid10):
        out[idx] = value
        idx += 1

    for hybrid in [hybrid10, hybrid8]:
        h_fracs = base_fractions(hybrid)
        h_stack = stack_summary(hybrid)
        values = [
            len(hybrid), h_fracs["A"], h_fracs["C"], h_fracs["G"], h_fracs["T"],
            gc_fraction(hybrid), purine_fraction(hybrid), wallace_tm(hybrid),
            h_stack[0], h_stack[1], h_stack[2], h_stack[3],
        ]
        out[idx:idx + len(values)] = values
        idx += len(values)

    hairpin40 = slice_rel(seq, -40, -1)
    hairpin50 = slice_rel(seq, -50, -1)
    mfe19 = rna_mfe(hairpin19)
    mfe40 = rna_mfe(hairpin40)
    mfe50 = rna_mfe(hairpin50)
    values = [
        mfe19, mfe40, mfe50,
        mfe19 / len(hairpin19) if hairpin19 else math.nan,
        mfe40 / len(hairpin40) if hairpin40 else math.nan,
        mfe50 / len(hairpin50) if hairpin50 else math.nan,
    ]
    out[idx:idx + len(values)] = values
    idx += len(values)

    center101 = slice_rel(seq, -50, 50)
    for region_seq in [seq, center101, upstream, downstream]:
        values = g4hunter_summary(region_seq)
        out[idx:idx + len(values)] = values
        idx += len(values)

    if idx != BASE_FEATURE_COUNT:
        raise RuntimeError(f"Base feature length mismatch: filled {idx}, expected {BASE_FEATURE_COUNT}")


def write_tsv(path, rows, header):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_fasta(path, seqs):
    with open(path, "w") as handle:
        for i, seq in enumerate(seqs):
            safe_seq = "".join(base if base in NUCS else "A" for base in seq)
            handle.write(f">row_{i}\n{safe_seq}\n")


def parse_dnashape_file(path, n_rows):
    rows = []
    current = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    rows.append(current)
                    current = []
                continue
            for token in line.split(","):
                token = token.strip()
                if token == "NA" or token == "":
                    current.append(math.nan)
                else:
                    current.append(float(token))
        if current:
            rows.append(current)
    if len(rows) != n_rows:
        raise RuntimeError(f"DNAshape row count mismatch for {path}: {len(rows)} vs {n_rows}")
    max_len = max(len(row) for row in rows)
    arr = np.full((n_rows, max_len), np.nan, dtype=np.float32)
    for i, row in enumerate(rows):
        arr[i, :len(row)] = row
    return arr


def finite_or_zero(values, stat):
    values = np.asarray(values, dtype=np.float32)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0
    if stat == "mean":
        return float(np.mean(finite))
    if stat == "sd":
        return float(np.std(finite))
    if stat == "min":
        return float(np.min(finite))
    if stat == "max":
        return float(np.max(finite))
    raise ValueError(stat)


def compute_dnashape_features(seqs, tmp_dir, species):
    n_rows = len(seqs)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fasta = tmp_dir / f"{species}_feature_sequences.fa"
    r_script = tmp_dir / "run_dnashaper.R"
    write_fasta(fasta, seqs)
    r_script.write_text(
        "\n".join(
            [
                "suppressPackageStartupMessages(library(DNAshapeR))",
                "args <- commandArgs(TRUE)",
                "fasta <- args[1]",
                "invisible(getShape(fasta))",
            ]
        )
        + "\n"
    )
    subprocess.run(["Rscript", str(r_script), str(fasta)], check=True, cwd=str(tmp_dir))

    n_shape_features = len(SHAPE_TYPES) * (len(SHAPE_REL_POSITIONS) + len(SHAPE_REGIONS) * len(SHAPE_STATS))
    out = np.zeros((n_rows, n_shape_features), dtype=np.float32)
    idx = 0
    for shape_type in SHAPE_TYPES:
        shape_path = Path(str(fasta) + f".{shape_type}")
        shape = parse_dnashape_file(shape_path, n_rows)
        for rel in SHAPE_REL_POSITIONS:
            pos = CENTER + rel
            if 0 <= pos < shape.shape[1]:
                vals = shape[:, pos]
                vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
                out[:, idx] = vals
            idx += 1
        for _, (start, end) in SHAPE_REGIONS.items():
            region = shape[:, max(0, start):min(end, shape.shape[1])]
            for stat in SHAPE_STATS:
                out[:, idx] = [finite_or_zero(row, stat) for row in region]
                idx += 1
    if idx != n_shape_features:
        raise RuntimeError(f"DNAshape feature count mismatch: {idx} vs {n_shape_features}")
    return out


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=sorted(FORMAL_SPECIES), required=True)
    parser.add_argument("--input", type=Path, help="Frozen strict500 TSV")
    parser.add_argument("--freeze-manifest", type=Path)
    parser.add_argument("--outdir", type=Path, help="New, empty output directory")
    parser.add_argument("--schema-only", action="store_true", help="Print the frozen feature schema and exit")
    args = parser.parse_args()

    if args.schema_only:
        print(f"n_features\t{len(FEATURE_NAMES)}")
        for group, count in sorted(Counter(FEATURE_GROUPS).items()):
            print(f"{group}\t{count}")
        return
    if args.input is None or args.freeze_manifest is None or args.outdir is None:
        parser.error("--input, --freeze-manifest, and --outdir are required unless --schema-only is used")

    input_path = args.input.resolve()
    manifest_path = args.freeze_manifest.resolve()
    outdir = args.outdir.resolve()
    if RNA is None:
        raise RuntimeError("ViennaRNA Python binding is required for the six RNA-hairpin/MFE features")
    if not input_path.is_file() or not manifest_path.is_file():
        raise RuntimeError("Frozen input table or manifest is missing")
    if outdir.exists():
        raise RuntimeError(f"Refusing to overwrite an existing output directory: {outdir}")
    with manifest_path.open() as handle:
        freeze_manifest = json.load(handle)
    input_hash = sha256_file(input_path)
    frozen_hashes = freeze_manifest.get("frozen_files", {})
    if input_hash not in frozen_hashes.values():
        raise RuntimeError("Input SHA256 is not recorded in the supplied freeze manifest")
    if "status" in freeze_manifest and freeze_manifest["status"] != "PASS":
        raise RuntimeError("Freeze manifest does not have PASS status")

    row_meta, seqs, labels, splits = [], [], [], []
    required_columns = {"window_id", "sequence", "y_binary", "split", "chrom", "start", "end", "center_1based", "genomic_block_id"}
    with input_path.open() as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise RuntimeError("Frozen table is missing required columns")
        for row in reader:
            seq = clean_seq(row["sequence"])
            if len(seq) != 201:
                raise RuntimeError(f"window {row['window_id']} is not 201 bp")
            label = int(row["y_binary"])
            if label not in {0, 1} or row["split"] not in {"train", "val", "test"}:
                raise RuntimeError("Frozen table has an invalid label or split")
            seqs.append(seq)
            labels.append(label)
            splits.append(row["split"])
            row_meta.append({
                "row_index": len(row_meta), "window_id": row["window_id"],
                "matched_positive_id": row.get("matched_positive_id", ""), "chrom": row["chrom"],
                "start": row["start"], "end": row["end"], "center_1based": row["center_1based"],
                "y_binary": row["y_binary"], "split": row["split"], "genomic_block_id": row["genomic_block_id"],
            })

    expected_rows = FORMAL_SPECIES[args.species]["strict_rows"]
    if len(seqs) != expected_rows or len({row["window_id"] for row in row_meta}) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} unique frozen rows, found {len(seqs)}")
    split_counts = Counter(splits)
    if set(split_counts) != {"train", "val", "test"}:
        raise RuntimeError("All frozen Train/Validation/Test splits are required")

    outdir.mkdir(parents=True)
    tool_tmp = outdir / "tool_tmp"
    n_features = len(FEATURE_NAMES)
    x = np.zeros((len(seqs), n_features), dtype=np.float32)
    for i, seq in enumerate(seqs):
        fill_features(seq, x[i])
        if (i + 1) % 10000 == 0:
            print(f"processed_base_feature_rows\t{i + 1}", flush=True)
    offset = BASE_FEATURE_COUNT
    print("computing_DNAshapeR_features", flush=True)
    shape = compute_dnashape_features(seqs, tool_tmp / "dnashaper", args.species)
    x[:, offset:offset + shape.shape[1]] = shape
    offset += shape.shape[1]
    if offset != n_features:
        raise RuntimeError(f"Feature length mismatch: filled {offset}, expected {n_features}")
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    np.savez_compressed(outdir / f"{args.species}_features_1827.npz", X=x, y=np.asarray(labels, dtype=np.int8), split=np.asarray(splits), feature_names=np.asarray(FEATURE_NAMES))
    write_tsv(outdir / "row_metadata.tsv", row_meta, list(row_meta[0]))
    write_tsv(outdir / "feature_names.tsv", [{"feature_index": i, "feature_name": n, "feature_group": g} for i, (n, g) in enumerate(zip(FEATURE_NAMES, FEATURE_GROUPS))], ["feature_index", "feature_name", "feature_group"])
    group_counts = Counter(FEATURE_GROUPS)
    write_tsv(outdir / "feature_group_counts.tsv", [{"feature_group": g, "n_features": c} for g, c in sorted(group_counts.items())], ["feature_group", "n_features"])
    finite = np.isfinite(x)
    zero_var = [FEATURE_NAMES[i] for i, value in enumerate(np.nanvar(x, axis=0)) if float(value) == 0.0]
    label_split_counts = Counter(zip(splits, labels))
    qc_rows = [
        {"metric": "status", "value": "PASS"}, {"metric": "species", "value": FORMAL_SPECIES[args.species]["scientific_name"]},
        {"metric": "input", "value": str(input_path)}, {"metric": "input_sha256", "value": input_hash},
        {"metric": "freeze_manifest", "value": str(manifest_path)}, {"metric": "n_rows", "value": len(seqs)},
        {"metric": "n_features", "value": n_features}, {"metric": "finite_fraction", "value": float(finite.mean())},
        {"metric": "zero_variance_feature_count", "value": len(zero_var)}, {"metric": "rna_python_binding_available", "value": RNA is not None},
    ]
    for split in ["train", "val", "test"]:
        qc_rows.extend([{"metric": f"{split}_rows", "value": split_counts[split]}, {"metric": f"{split}_positive", "value": label_split_counts[(split, 1)]}, {"metric": f"{split}_negative", "value": label_split_counts[(split, 0)]}])
    write_tsv(outdir / "feature_matrix_qc.tsv", qc_rows, ["metric", "value"])
    write_tsv(outdir / "zero_variance_features.tsv", [{"feature_name": n} for n in zero_var], ["feature_name"])
    preview_header = ["row_index", "window_id", "y_binary", "split"] + FEATURE_NAMES[:30]
    with gzip.open(outdir / "feature_matrix_preview_first20.tsv.gz", "wt", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(preview_header)
        for i in range(min(20, len(seqs))):
            writer.writerow([i, row_meta[i]["window_id"], labels[i], splits[i]] + [x[i, j] for j in range(30)])
    print(f"status\tPASS\ninput_sha256\t{input_hash}\noutput_dir\t{outdir}\nn_rows\t{len(seqs)}\nn_features\t{n_features}")


if __name__ == "__main__":
    main()
