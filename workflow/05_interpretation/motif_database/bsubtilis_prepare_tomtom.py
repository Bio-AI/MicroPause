#!/usr/bin/env python3
"""Prepare B. subtilis TF-MoDISco queries and known-TF motif databases."""

import argparse
import collections
import datetime as dt
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import requests


COLLECTF_URL = "https://collectf.org/CollecTF.db.gz"
REGPRECISE_URL = (
    "https://regprecise.lbl.gov/ExportServlet?genomeId=52&type=site"
)
GENOME_ACCESSION = "NC_000964.3"
MIN_SITES = 3
CORE_FRACTION = 0.30
PSEUDOCOUNT = 0.5
BASES = np.array(list("ACGT"))


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(url, attempts=4):
    last = None
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            return response.content, dict(response.headers)
        except requests.RequestException as exc:
            last = exc
            if attempt < attempts:
                time.sleep(3 * attempt)
    raise RuntimeError(f"Failed to download {url}: {last}")


def fasta_background(path):
    counts = dict.fromkeys("ACGT", 0)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(">"):
                continue
            for base in line.strip().upper():
                if base in counts:
                    counts[base] += 1
    total = sum(counts.values())
    if total == 0:
        raise ValueError(f"No A/C/G/T bases in {path}")
    return {base: counts[base] / total for base in "ACGT"}, counts


def safe_id(text):
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip())
    return cleaned.strip("_") or "unnamed"


def pwm_from_sequences(sequences):
    width = len(sequences[0])
    if any(len(sequence) != width for sequence in sequences):
        raise ValueError("PWM input sequences have inconsistent widths")
    counts = np.full((width, 4), PSEUDOCOUNT, dtype=float)
    index = {base: i for i, base in enumerate("ACGT")}
    for sequence in sequences:
        for position, base in enumerate(sequence):
            counts[position, index[base]] += 1.0
    return counts / counts.sum(axis=1, keepdims=True)


def write_meme(path, motifs, background, source_note):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("MEME version 5\n\n")
        handle.write("ALPHABET= ACGT\n\n")
        handle.write("strands: + -\n\n")
        handle.write("Background letter frequencies\n")
        handle.write(
            " ".join(f"{base} {background[base]:.8f}" for base in "ACGT")
            + "\n\n"
        )
        for motif in motifs:
            handle.write(f"MOTIF {motif['id']} {motif['alt_id']}\n")
            handle.write(
                "letter-probability matrix: alength= 4 "
                f"w= {motif['matrix'].shape[0]} "
                f"nsites= {motif['nsites']} E= 0\n"
            )
            for row in motif["matrix"]:
                handle.write(" ".join(f"{value:.8f}" for value in row) + "\n")
            handle.write("\n")
        handle.write(f"# Source: {source_note}\n")


def dominant_width(sequences):
    counts = collections.Counter(map(len, sequences))
    # Prefer the shorter width only when counts tie, avoiding long flanking outliers.
    width, count = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0]
    return width, count, dict(sorted(counts.items()))


def build_collectf(db_path, background, out_root):
    connection = sqlite3.connect(db_path)
    query = """
        SELECT DISTINCT TF.TF_id, TF.name, TFI.uniprot_accession,
               SI.site_id, CURSI.annotated_seq, SI.start, SI.end, SI.strand,
               PUB.pmid
        FROM core_tf TF
        JOIN core_tfinstance TFI ON TF.TF_id = TFI.TF_id
        JOIN core_curation_TF_instances CTI
          ON TFI.TF_instance_id = CTI.tfinstance_id
        JOIN core_curation CUR ON CTI.curation_id = CUR.curation_id
        JOIN core_curation_siteinstance CURSI
          ON CUR.curation_id = CURSI.curation_id
        JOIN core_siteinstance SI
          ON CURSI.site_instance_id = SI.site_id
        JOIN core_genome G ON SI.genome_id = G.genome_id
        JOIN core_publication PUB ON CUR.publication_id = PUB.publication_id
        WHERE G.genome_accession = ?
    """
    rows = connection.execute(query, (GENOME_ACCESSION,)).fetchall()
    connection.close()
    grouped = collections.defaultdict(list)
    for tf_id, tf_name, uniprot, site_id, seq, start, end, strand, pmid in rows:
        sequence = re.sub(r"[^ACGT]", "", str(seq).upper())
        if sequence:
            grouped[(int(tf_id), str(tf_name))].append(
                {
                    "site_id": int(site_id),
                    "sequence": sequence,
                    "start": int(start),
                    "end": int(end),
                    "strand": int(strand),
                    "uniprot": str(uniprot),
                    "pmid": str(pmid),
                }
            )

    motifs, manifest = [], []
    for (tf_id, tf_name), records in sorted(grouped.items(), key=lambda x: x[0][1].lower()):
        by_site = collections.defaultdict(set)
        for record in records:
            by_site[record["site_id"]].add(record["sequence"])
        conflicts = {site: seqs for site, seqs in by_site.items() if len(seqs) > 1}
        if conflicts:
            raise ValueError(f"Conflicting CollecTF sequences for {tf_name}: {conflicts}")
        site_sequences = [next(iter(by_site[site])) for site in sorted(by_site)]
        width, modal_count, width_counts = dominant_width(site_sequences)
        used = [sequence for sequence in site_sequences if len(sequence) == width]
        accepted = len(used) >= MIN_SITES
        motif_id = f"COLLECTF__{safe_id(tf_name)}"
        uniprots = sorted({record["uniprot"] for record in records})
        pmids = sorted({record["pmid"] for record in records})
        manifest.append(
            {
                "database": "collectf_experimental_exact_genome",
                "motif_id": motif_id,
                "tf_name": tf_name,
                "locus_tag": "",
                "uniprot_accessions": ",".join(uniprots),
                "pmids": ",".join(pmids),
                "n_raw_unique_sites": len(site_sequences),
                "dominant_width": width,
                "n_sites_used": len(used),
                "n_sites_excluded_nonmodal_width": len(site_sequences) - len(used),
                "width_counts": json.dumps(width_counts, sort_keys=True),
                "accepted_min_3_sites": accepted,
                "source_url": COLLECTF_URL,
            }
        )
        if accepted:
            motifs.append(
                {
                    "id": motif_id,
                    "alt_id": motif_id,
                    "matrix": pwm_from_sequences(used),
                    "nsites": len(used),
                }
            )
    table = pd.DataFrame(manifest)
    table.to_csv(out_root / "collectf_motif_manifest.tsv", sep="\t", index=False)
    write_meme(
        out_root / "collectf_bsub168_min3.meme",
        motifs,
        background,
        "CollecTF exact genome accession NC_000964.3; curated annotated_seq; modal width; min 3 sites",
    )
    return table, motifs


def parse_regprecise(text):
    grouped = collections.OrderedDict()
    current_tf = None
    current_header = None
    sequence_parts = []

    def flush():
        nonlocal current_header, sequence_parts
        if current_tf is not None and current_header is not None:
            sequence = re.sub(r"[^ACGT]", "", "".join(sequence_parts).upper())
            if sequence:
                grouped[current_tf].append((current_header, sequence))
        current_header = None
        sequence_parts = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("# TF - "):
            flush()
            current_tf = line[len("# TF - ") :].strip()
            grouped.setdefault(current_tf, [])
        elif line.startswith(">"):
            flush()
            current_header = line[1:]
        elif line and not line.startswith("#") and current_header is not None:
            sequence_parts.append(line)
    flush()
    return grouped


def build_regprecise(text, background, out_root):
    grouped = parse_regprecise(text)
    motifs, manifest = [], []
    for raw_name, entries in grouped.items():
        sequences = [sequence for _, sequence in entries]
        width, modal_count, width_counts = dominant_width(sequences)
        used = [sequence for sequence in sequences if len(sequence) == width]
        accepted = len(used) >= MIN_SITES
        if ":" in raw_name:
            tf_name, locus = [piece.strip() for piece in raw_name.split(":", 1)]
        else:
            tf_name, locus = raw_name.strip(), ""
        motif_id = f"REGPRECISE__{safe_id(tf_name)}"
        manifest.append(
            {
                "database": "regprecise_v3.2_bsub168",
                "motif_id": motif_id,
                "tf_name": tf_name,
                "locus_tag": locus,
                "uniprot_accessions": "",
                "pmids": "",
                "n_raw_unique_sites": len(sequences),
                "dominant_width": width,
                "n_sites_used": len(used),
                "n_sites_excluded_nonmodal_width": len(sequences) - len(used),
                "width_counts": json.dumps(width_counts, sort_keys=True),
                "accepted_min_3_sites": accepted,
                "source_url": REGPRECISE_URL,
            }
        )
        if accepted:
            motifs.append(
                {
                    "id": motif_id,
                    "alt_id": motif_id,
                    "matrix": pwm_from_sequences(used),
                    "nsites": len(used),
                }
            )
    table = pd.DataFrame(manifest)
    table.to_csv(out_root / "regprecise_motif_manifest.tsv", sep="\t", index=False)
    write_meme(
        out_root / "regprecise_bsub168_min3.meme",
        motifs,
        background,
        "RegPrecise v3.2 genome_id=52 regulatory-site export; modal width; min 3 sites",
    )
    return table, motifs


def export_tfmodisco_queries(h5_path, split_name, out_root, background):
    motifs, rows = [], []
    with h5py.File(h5_path, "r") as handle:
        names = sorted(
            handle["pos_patterns"].keys(),
            key=lambda name: int(name.rsplit("_", 1)[1]),
        )
        for name in names:
            group = handle["pos_patterns"][name]
            probability = np.asarray(group["sequence"][...], dtype=float)
            row_sums = probability.sum(axis=1, keepdims=True)
            if np.any(row_sums <= 0):
                raise ValueError(f"Zero-probability sequence row in {name}")
            probability = probability / row_sums
            contribution = np.asarray(group["contrib_scores"][...], dtype=float)
            absolute_profile = np.abs(contribution).sum(axis=1)
            informative = np.flatnonzero(
                absolute_profile >= CORE_FRACTION * absolute_profile.max()
            )
            if informative.size == 0:
                raise ValueError(f"No informative positions for {name}")
            core_start = int(informative[0])
            core_end = int(informative[-1]) + 1
            core = probability[core_start:core_end]
            n_seqlets = int(np.ravel(group["seqlets"]["n_seqlets"][...])[0])
            consensus = "".join(BASES[np.argmax(core, axis=1)])
            motifs.append(
                {
                    "id": name,
                    "alt_id": f"{split_name}_{name}",
                    "matrix": core,
                    "nsites": n_seqlets,
                }
            )
            rows.append(
                {
                    "split": split_name,
                    "pattern": name,
                    "n_seqlets": n_seqlets,
                    "full_width": int(probability.shape[0]),
                    "core_start_index_0based": core_start,
                    "core_end_index_exclusive_0based": core_end,
                    "core_width": int(core.shape[0]),
                    "core_consensus": consensus,
                    "core_definition": "first-to-last abs contribution profile >=30% of pattern maximum",
                    "source_h5": str(h5_path),
                    "source_h5_sha256": sha256_file(h5_path),
                }
            )
    query_path = out_root / f"{split_name}_tfmodisco_core_motifs.meme"
    write_meme(
        query_path,
        motifs,
        background,
        f"{split_name} TF-MoDISco contribution-defined cores from {h5_path}",
    )
    pd.DataFrame(rows).to_csv(
        out_root / f"{split_name}_query_manifest.tsv", sep="\t", index=False
    )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-h5", type=Path, required=True)
    parser.add_argument("--test-h5", type=Path, required=True)
    parser.add_argument("--genome-fasta", type=Path, required=True)
    parser.add_argument("--db-work-root", type=Path, required=True)
    parser.add_argument("--out-work-root", type=Path, required=True)
    args = parser.parse_args()

    args.db_work_root.mkdir(parents=True, exist_ok=False)
    args.out_work_root.mkdir(parents=True, exist_ok=False)
    background, base_counts = fasta_background(args.genome_fasta)

    collectf_bytes, collectf_headers = download(COLLECTF_URL)
    if not collectf_bytes.startswith(b"SQLite format 3\x00"):
        raise ValueError("CollecTF download is not an SQLite database")
    collectf_path = args.db_work_root / "collectf_CollecTF.db"
    collectf_path.write_bytes(collectf_bytes)

    regprecise_bytes, regprecise_headers = download(REGPRECISE_URL)
    regprecise_text = regprecise_bytes.decode("iso-8859-1")
    if "# TF - " not in regprecise_text:
        raise ValueError("RegPrecise export lacks expected TF headers")
    regprecise_path = args.db_work_root / "regprecise_genome52_sites.fasta"
    regprecise_path.write_bytes(regprecise_bytes)

    collectf_table, collectf_motifs = build_collectf(
        collectf_path, background, args.db_work_root
    )
    regprecise_table, regprecise_motifs = build_regprecise(
        regprecise_text, background, args.db_work_root
    )
    combined = pd.concat([collectf_table, regprecise_table], ignore_index=True)
    combined.to_csv(
        args.db_work_root / "known_tf_motif_manifest.tsv", sep="\t", index=False
    )

    validation_rows = export_tfmodisco_queries(
        args.validation_h5, "validation", args.out_work_root, background
    )
    test_rows = export_tfmodisco_queries(
        args.test_h5, "test", args.out_work_root, background
    )

    source_qc = {
        "status": "pass",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "species": "Bacillus subtilis subsp. subtilis str. 168",
        "genome_accession": GENOME_ACCESSION,
        "database_policy": {
            "minimum_sites": MIN_SITES,
            "variable_width_handling": "retain modal width; shorter width wins count ties",
            "pwm_pseudocount_per_base_per_position": PSEUDOCOUNT,
            "primary": "CollecTF curated experimental sites from exact genome accession",
            "secondary": "RegPrecise v3.2 strain-specific curated regulons",
        },
        "sources": {
            "collectf": {
                "url": COLLECTF_URL,
                "bytes": len(collectf_bytes),
                "sha256": sha256_bytes(collectf_bytes),
                "content_type": collectf_headers.get("Content-Type"),
                "tf_groups_total": int(len(collectf_table)),
                "motifs_accepted": int(len(collectf_motifs)),
            },
            "regprecise": {
                "url": REGPRECISE_URL,
                "bytes": len(regprecise_bytes),
                "sha256": sha256_bytes(regprecise_bytes),
                "content_type": regprecise_headers.get("Content-Type"),
                "tf_groups_total": int(len(regprecise_table)),
                "motifs_accepted": int(len(regprecise_motifs)),
            },
        },
        "genome_fasta": str(args.genome_fasta),
        "genome_fasta_sha256": sha256_file(args.genome_fasta),
        "background_counts": base_counts,
        "background_frequencies": background,
        "validation_patterns": len(validation_rows),
        "test_patterns": len(test_rows),
    }
    (args.db_work_root / "database_preparation_qc.json").write_text(
        json.dumps(source_qc, indent=2), encoding="utf-8"
    )
    resource_hashes = {}
    for path in sorted(args.db_work_root.iterdir()):
        if path.is_file() and path.name != "resource_manifest.json":
            resource_hashes[path.name] = sha256_file(path)
    (args.db_work_root / "resource_manifest.json").write_text(
        json.dumps({"status": "pass", "sha256": resource_hashes}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(source_qc, indent=2))


if __name__ == "__main__":
    main()
