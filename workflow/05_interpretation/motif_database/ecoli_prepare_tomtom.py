#!/usr/bin/env python3
import argparse
import hashlib
import html
import json
import re
import time
from pathlib import Path
from urllib.parse import quote

import certifi
import h5py
import numpy as np
import pandas as pd
import requests


BASE_URL = "https://regulondb.ccg.unam.mx/wdps"
SUBSETS = {
    "confirmed_strong_tfbs": 97,
    "all_tfbs": 109,
}
BASES = np.array(["A", "C", "G", "T"])


def get_text(session, url, attempts=4):
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            response = session.get(url, timeout=60)
            response.raise_for_status()
            return response.text
        except requests.RequestException as exc:
            last_error = exc
            if attempt < attempts:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download {url}: {last_error}")


def get_json(session, url):
    return json.loads(get_text(session, url))


def extract_probability_matrix(raw_text, tf_name):
    text = html.unescape(raw_text)
    text = re.sub(r"^\s*<html><body><pre>", "", text, flags=re.I)
    text = re.sub(r"</pre></body></html>\s*$", "", text, flags=re.I)
    pattern = re.compile(
        r"letter-probability matrix:\s*"
        r"alength=\s*4\s+w=\s*(\d+)\s+nsites=\s*(\d+)\s+E=\s*([^\s]+)",
        flags=re.I,
    )
    match = pattern.search(text)
    if not match:
        raise ValueError(f"No letter-probability matrix found for {tf_name}")

    width = int(match.group(1))
    nsites = int(match.group(2))
    evalue = match.group(3)
    matrix = []
    for line in text[match.end() :].splitlines():
        fields = line.strip().split()
        if not fields:
            continue
        if len(fields) < 4:
            break
        try:
            row = [float(value) for value in fields[:4]]
        except ValueError:
            break
        matrix.append(row)
        if len(matrix) == width:
            break
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (width, 4):
        raise ValueError(
            f"Unexpected matrix shape for {tf_name}: {matrix.shape}, "
            f"expected {(width, 4)}"
        )
    row_sums = matrix.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=2e-3):
        raise ValueError(f"Rows do not sum to 1 for {tf_name}")
    matrix = matrix / row_sums[:, None]
    return matrix, nsites, evalue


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
        raise ValueError(f"No A/C/G/T bases found in {path}")
    return {base: counts[base] / total for base in "ACGT"}, counts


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
            handle.write(
                f"MOTIF {motif['id']} {motif.get('alt_id', motif['id'])}\n"
            )
            handle.write(
                "letter-probability matrix: alength= 4 "
                f"w= {motif['matrix'].shape[0]} "
                f"nsites= {motif['nsites']} E= {motif.get('evalue', 0)}\n"
            )
            for row in motif["matrix"]:
                handle.write(" ".join(f"{value:.8f}" for value in row) + "\n")
            if motif.get("url"):
                handle.write(f"URL {motif['url']}\n")
            handle.write("\n")
        handle.write(f"# Source: {source_note}\n")


def prepare_regulondb(session, db_root, background):
    db_root.mkdir(parents=True, exist_ok=False)
    readme_url = f"{BASE_URL}/metadata/meme/README.md"
    readme = get_text(session, readme_url)
    (db_root / "REGULONDB_README.md").write_text(
        readme, encoding="utf-8"
    )

    database_summary = {}
    for subset, expected_count in SUBSETS.items():
        subset_root = db_root / subset
        subset_root.mkdir()
        metadata_url = f"{BASE_URL}/metadata/meme/{subset}"
        records = get_json(session, metadata_url)
        if len(records) != expected_count:
            raise ValueError(
                f"{subset} contains {len(records)} records; "
                f"expected {expected_count}"
            )
        (subset_root / "metadata.json").write_text(
            json.dumps(records, indent=2),
            encoding="utf-8",
        )

        motifs = []
        manifest_rows = []
        for record in records:
            tf_name = record["label"]
            encoded_tf = quote(tf_name, safe="-_")
            source_url = f"{BASE_URL}/meme/{subset}/{encoded_tf}/meme.txt"
            raw_text = get_text(session, source_url)
            tf_dir = subset_root / tf_name
            tf_dir.mkdir()
            raw_path = tf_dir / "meme.txt"
            raw_path.write_text(raw_text, encoding="utf-8")
            matrix, nsites, evalue = extract_probability_matrix(
                raw_text, tf_name
            )
            motifs.append(
                {
                    "id": tf_name.replace(" ", "_"),
                    "alt_id": tf_name.replace(" ", "_"),
                    "matrix": matrix,
                    "nsites": nsites,
                    "evalue": evalue,
                    "url": source_url,
                }
            )
            manifest_rows.append(
                {
                    "tf_name": tf_name,
                    "width": matrix.shape[0],
                    "nsites": nsites,
                    "source_evalue": evalue,
                    "source_url": source_url,
                    "sha256": hashlib.sha256(
                        raw_text.encode("utf-8")
                    ).hexdigest(),
                }
            )

        combined_path = (
            db_root / f"regulondb_v12_pssm_v5_{subset}.meme"
        )
        write_meme(
            combined_path,
            motifs,
            background,
            f"RegulonDB v12 PSSM v5 {subset}; {metadata_url}",
        )
        manifest = pd.DataFrame(manifest_rows)
        manifest.to_csv(
            subset_root / "motif_manifest.tsv",
            sep="\t",
            index=False,
            encoding="utf-8",
        )
        database_summary[subset] = {
            "n_motifs": len(motifs),
            "combined_meme": str(combined_path),
            "width_min": int(manifest["width"].min()),
            "width_median": float(manifest["width"].median()),
            "width_max": int(manifest["width"].max()),
            "nsites_min": int(manifest["nsites"].min()),
            "nsites_max": int(manifest["nsites"].max()),
        }
    return database_summary


def export_tfmodisco_queries(h5_path, split_name, out_root, background):
    motifs = []
    rows = []
    with h5py.File(h5_path, "r") as handle:
        names = sorted(
            handle["pos_patterns"].keys(),
            key=lambda name: int(name.rsplit("_", 1)[1]),
        )
        for name in names:
            group = handle["pos_patterns"][name]
            probability = np.asarray(group["sequence"][...], dtype=float)
            probability /= probability.sum(axis=1, keepdims=True)
            contribution = np.asarray(
                group["contrib_scores"][...], dtype=float
            )
            absolute_profile = np.abs(contribution).sum(axis=1)
            informative = np.flatnonzero(
                absolute_profile >= 0.30 * absolute_profile.max()
            )
            if informative.size == 0:
                raise ValueError(f"No informative positions found for {name}")
            core_start = int(informative[0])
            core_end = int(informative[-1]) + 1
            core = probability[core_start:core_end]
            n_seqlets = int(
                np.ravel(group["seqlets"]["n_seqlets"][...])[0]
            )
            consensus = "".join(BASES[np.argmax(core, axis=1)])
            motifs.append(
                {
                    "id": name,
                    "alt_id": f"{split_name}_{name}",
                    "matrix": core,
                    "nsites": n_seqlets,
                    "evalue": 0,
                }
            )
            rows.append(
                {
                    "split": split_name,
                    "pattern": name,
                    "n_seqlets": n_seqlets,
                    "full_width": probability.shape[0],
                    "core_start_index_0based": core_start,
                    "core_end_index_exclusive_0based": core_end,
                    "core_width": core.shape[0],
                    "core_consensus": consensus,
                    "core_definition": (
                        "first-to-last position with absolute contribution "
                        "profile >=30% of the pattern maximum"
                    ),
                    "source_h5": str(h5_path),
                }
            )
    query_path = out_root / f"{split_name}_tfmodisco_core_motifs.meme"
    write_meme(
        query_path,
        motifs,
        background,
        f"{split_name} TF-MoDISco core motifs from {h5_path}",
    )
    pd.DataFrame(rows).to_csv(
        out_root / f"{split_name}_query_manifest.tsv",
        sep="\t",
        index=False,
        encoding="utf-8",
    )
    return {
        "split": split_name,
        "n_motifs": len(motifs),
        "query_meme": str(query_path),
        "widths": [int(motif["matrix"].shape[0]) for motif in motifs],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-h5", type=Path, required=True)
    parser.add_argument("--test-h5", type=Path, required=True)
    parser.add_argument("--genome-fasta", type=Path, required=True)
    parser.add_argument("--ca-bundle", type=Path, required=True)
    parser.add_argument("--db-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()

    for path in [
        args.validation_h5,
        args.test_h5,
        args.genome_fasta,
        args.ca_bundle,
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.db_root.exists():
        raise FileExistsError(args.db_root)
    if args.out_root.exists():
        raise FileExistsError(args.out_root)

    background, base_counts = fasta_background(args.genome_fasta)
    args.out_root.mkdir(parents=True, exist_ok=False)

    session = requests.Session()
    session.verify = str(args.ca_bundle)
    session.headers.update(
        {"User-Agent": "IDIBELL-szhao-Ecoli-pause-motif-analysis/1.0"}
    )

    database_summary = prepare_regulondb(
        session, args.db_root, background
    )
    query_summary = [
        export_tfmodisco_queries(
            args.validation_h5, "validation", args.out_root, background
        ),
        export_tfmodisco_queries(
            args.test_h5, "test", args.out_root, background
        ),
    ]
    qc = {
        "status": "pass",
        "regulondb_source": (
            "RegulonDB v12 PSSM v5 official /wdps/meme endpoints"
        ),
        "tls_ca_bundle": str(args.ca_bundle),
        "database_summary": database_summary,
        "query_summary": query_summary,
        "genome_fasta": str(args.genome_fasta),
        "genome_base_counts": base_counts,
        "genome_background": background,
        "query_core_rule": (
            "Same predeclared rule as validation logo summary: first-to-last "
            "position with absolute contribution >=30% of pattern maximum"
        ),
    }
    (args.out_root / "input_preparation_qc.json").write_text(
        json.dumps(qc, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(qc, indent=2))


if __name__ == "__main__":
    main()
