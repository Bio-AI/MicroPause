#!/usr/bin/env python3
"""Summarize B. subtilis Tomtom known-TF motif annotations."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


RUNS = {
    "validation_collectf": ("validation", "collectf_experimental_exact_genome"),
    "test_collectf": ("test", "collectf_experimental_exact_genome"),
    "validation_regprecise": ("validation", "regprecise_v3.2_bsub168"),
    "test_regprecise": ("test", "regprecise_v3.2_bsub168"),
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_tomtom(path):
    table = pd.read_csv(path, sep="\t", comment="#")
    for column in ["Optimal_offset", "p-value", "E-value", "q-value", "Overlap"]:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    return table


def summarize_run(run_name, split_name, database_name, out_root, motif_metadata):
    query_manifest = pd.read_csv(
        out_root / f"{split_name}_query_manifest.tsv", sep="\t"
    )
    queries = query_manifest[["pattern", "core_width", "core_consensus"]].rename(
        columns={"pattern": "Query_ID"}
    )
    table = load_tomtom(out_root / run_name / "tomtom.tsv")
    table.insert(0, "run", run_name)
    table.insert(1, "split", split_name)
    table.insert(2, "database", database_name)
    table = table.merge(
        motif_metadata,
        left_on="Target_ID",
        right_on="motif_id",
        how="left",
        validate="many_to_one",
    )
    table.to_csv(out_root / f"{run_name}_all_matches.tsv", sep="\t", index=False)

    if table.empty:
        top_raw = pd.DataFrame(
            columns=[
                "Query_ID",
                "Target_ID",
                "q-value",
                "p-value",
                "E-value",
                "Overlap",
                "Orientation",
                "target_tf_name",
                "target_locus_tag",
                "target_n_sites",
            ]
        )
        counts = pd.Series(dtype=int, name="n_significant_q_le_0.05")
    else:
        ordered = table.sort_values(
            ["Query_ID", "q-value", "p-value", "E-value"], kind="mergesort"
        )
        top_raw = ordered.groupby("Query_ID", as_index=False).first()
        counts = (
            table.assign(significant=table["q-value"] <= 0.05)
            .groupby("Query_ID")["significant"]
            .sum()
            .astype(int)
            .rename("n_significant_q_le_0.05")
        )
    top = queries.merge(top_raw, on="Query_ID", how="left")
    top = top.merge(counts, left_on="Query_ID", right_index=True, how="left")
    top["n_significant_q_le_0.05"] = (
        top["n_significant_q_le_0.05"].fillna(0).astype(int)
    )
    top["top_hit_significant_q_le_0.05"] = top["q-value"].le(0.05).fillna(False)
    # The grouped Tomtom rows already carry run/split/database metadata.
    # Recreate those columns explicitly so their position and values are stable.
    top = top.drop(columns=["run", "split", "database"], errors="ignore")
    top.insert(0, "run", run_name)
    top.insert(1, "split", split_name)
    top.insert(2, "database", database_name)
    top.to_csv(out_root / f"{run_name}_top_hits.tsv", sep="\t", index=False)
    return table, top


def prefix_top(top, prefix):
    keep = [
        "Query_ID",
        "Target_ID",
        "q-value",
        "p-value",
        "E-value",
        "Overlap",
        "Orientation",
        "target_tf_name",
        "target_locus_tag",
        "target_n_sites",
        "n_significant_q_le_0.05",
        "top_hit_significant_q_le_0.05",
    ]
    out = top[keep].copy()
    return out.rename(
        columns={column: f"{prefix}_{column}" for column in keep if column != "Query_ID"}
    )


def validation_test_consistency(out_root, comparison_path, top_tables):
    comparison = pd.read_csv(comparison_path, sep="\t")
    result = comparison.copy()
    for short, database in [("collectf", "collectf"), ("regprecise", "regprecise")]:
        val = prefix_top(top_tables[f"validation_{database}"], f"validation_{short}")
        val = val.rename(columns={"Query_ID": "validation_pattern"})
        test = prefix_top(top_tables[f"test_{database}"], f"test_{short}")
        test = test.rename(columns={"Query_ID": "best_test_pattern"})
        result = result.merge(val, on="validation_pattern", how="left")
        result = result.merge(test, on="best_test_pattern", how="left")
        same = (
            result[f"validation_{short}_top_hit_significant_q_le_0.05"].fillna(False)
            & result[f"test_{short}_top_hit_significant_q_le_0.05"].fillna(False)
            & (
                result[f"validation_{short}_Target_ID"]
                == result[f"test_{short}_Target_ID"]
            )
        )
        result[f"same_significant_top_tf_{short}_validation_test"] = same
    result.to_csv(
        out_root / "validation_test_known_tf_consistency.tsv", sep="\t", index=False
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--db-root", type=Path, required=True)
    parser.add_argument("--comparison-tsv", type=Path, required=True)
    args = parser.parse_args()

    motif_manifest = pd.read_csv(
        args.db_root / "known_tf_motif_manifest.tsv", sep="\t"
    )
    accepted = motif_manifest["accepted_min_3_sites"].astype(str).str.lower().eq("true")
    motif_metadata = motif_manifest.loc[
        accepted,
        ["motif_id", "tf_name", "locus_tag", "n_sites_used"],
    ].rename(
        columns={
            "tf_name": "target_tf_name",
            "locus_tag": "target_locus_tag",
            "n_sites_used": "target_n_sites",
        }
    )
    if motif_metadata["motif_id"].duplicated().any():
        duplicates = motif_metadata.loc[
            motif_metadata["motif_id"].duplicated(False), "motif_id"
        ].tolist()
        raise ValueError(f"Duplicate target motif IDs: {duplicates}")

    all_tables, top_tables = [], {}
    for run_name, (split_name, database_name) in RUNS.items():
        table, top = summarize_run(
            run_name, split_name, database_name, args.out_root, motif_metadata
        )
        all_tables.append(table)
        top_tables[run_name] = top
    pd.concat(all_tables, ignore_index=True).to_csv(
        args.out_root / "all_tomtom_matches_combined.tsv", sep="\t", index=False
    )
    all_top = pd.concat(top_tables.values(), ignore_index=True)
    all_top.to_csv(args.out_root / "all_top_hits_combined.tsv", sep="\t", index=False)
    significant = pd.concat(all_tables, ignore_index=True)
    significant = significant[significant["q-value"] <= 0.05].copy()
    significant.to_csv(
        args.out_root / "significant_matches_q_le_0.05.tsv", sep="\t", index=False
    )
    consistency = validation_test_consistency(
        args.out_root, args.comparison_tsv, top_tables
    )

    def count_significant(run):
        return int(top_tables[run]["top_hit_significant_q_le_0.05"].sum())

    qc = {
        "status": "pass",
        "primary_database": "CollecTF exact-genome experimentally curated TFBS motifs",
        "secondary_database": "RegPrecise v3.2 B. subtilis 168 curated regulons",
        "tomtom_parameters": {
            "distance": "pearson",
            "minimum_overlap_bp": 5,
            "reported_threshold": 1.0,
            "interpretation_q_value_threshold": 0.05,
            "query_core": "first-to-last abs contribution profile >=30% of pattern maximum",
        },
        "validation_patterns": int(
            pd.read_csv(args.out_root / "validation_query_manifest.tsv", sep="\t").shape[0]
        ),
        "test_patterns": int(
            pd.read_csv(args.out_root / "test_query_manifest.tsv", sep="\t").shape[0]
        ),
        "validation_query_cores_shorter_than_minimum_overlap": int(
            (
                pd.read_csv(args.out_root / "validation_query_manifest.tsv", sep="\t")[
                    "core_width"
                ]
                < 5
            ).sum()
        ),
        "test_query_cores_shorter_than_minimum_overlap": int(
            (
                pd.read_csv(args.out_root / "test_query_manifest.tsv", sep="\t")[
                    "core_width"
                ]
                < 5
            ).sum()
        ),
        "validation_with_significant_collectf_hit": count_significant("validation_collectf"),
        "test_with_significant_collectf_hit": count_significant("test_collectf"),
        "validation_with_significant_regprecise_hit": count_significant("validation_regprecise"),
        "test_with_significant_regprecise_hit": count_significant("test_regprecise"),
        "validation_test_pairs_same_significant_collectf_top_tf": int(
            consistency["same_significant_top_tf_collectf_validation_test"].sum()
        ),
        "validation_test_pairs_same_significant_regprecise_top_tf": int(
            consistency["same_significant_top_tf_regprecise_validation_test"].sum()
        ),
        "interpretation_warning": (
            "Tomtom similarity provides candidate TF-family annotations only; it does not "
            "demonstrate in-vivo TF binding, pausing causality, or promoter function."
        ),
    }
    (args.out_root / "tomtom_known_tf_summary_qc.json").write_text(
        json.dumps(qc, indent=2), encoding="utf-8"
    )
    (args.out_root / "METHODS_NOTE.md").write_text(
        "# B. subtilis known-TF motif annotation\n\n"
        "Validation-discovery and test-confirmation TF-MoDISco contribution-defined cores "
        "were queried separately with Tomtom 5.5.9 (Pearson distance, minimum overlap 5 bp). "
        "CollecTF exact-genome experimental motifs are primary; RegPrecise v3.2 strain-specific "
        "regulons provide broader secondary coverage. BH q <= 0.05 denotes motif similarity, "
        "not TF binding or causal regulation.\n",
        encoding="utf-8",
    )

    hashes = {}
    for path in sorted(args.out_root.rglob("*")):
        if path.is_file() and path.name not in {"result_manifest.json", "TOMTOM_COMPLETE"}:
            hashes[str(path.relative_to(args.out_root))] = sha256_file(path)
    (args.out_root / "result_manifest.json").write_text(
        json.dumps({"status": "pass", "sha256": hashes}, indent=2),
        encoding="utf-8",
    )
    (args.out_root / "TOMTOM_COMPLETE").write_text("PASS\n", encoding="utf-8")
    print(json.dumps(qc, indent=2))


if __name__ == "__main__":
    main()
