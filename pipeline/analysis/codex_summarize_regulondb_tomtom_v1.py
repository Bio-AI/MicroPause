#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import pandas as pd


RUNS = {
    "validation_confirmed_strong": (
        "validation",
        "confirmed_strong_tfbs",
    ),
    "test_confirmed_strong": ("test", "confirmed_strong_tfbs"),
    "validation_all": ("validation", "all_tfbs"),
    "test_all": ("test", "all_tfbs"),
}


def load_tomtom(path):
    table = pd.read_csv(path, sep="\t", comment="#")
    numeric = [
        "Optimal_offset",
        "p-value",
        "E-value",
        "q-value",
        "Overlap",
    ]
    for column in numeric:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    if table.empty:
        raise ValueError(f"Empty Tomtom table: {path}")
    return table


def summarize_run(run_name, split_name, database_name, out_root):
    tomtom_path = out_root / run_name / "tomtom.tsv"
    table = load_tomtom(tomtom_path)
    table.insert(0, "run", run_name)
    table.insert(1, "split", split_name)
    table.insert(2, "database", database_name)
    table.to_csv(
        out_root / f"{run_name}_all_matches.tsv", sep="\t", index=False
    )

    ordered = table.sort_values(
        ["Query_ID", "q-value", "p-value", "E-value"],
        kind="mergesort",
    )
    top = ordered.groupby("Query_ID", as_index=False).first()
    significant_counts = (
        table.assign(significant=table["q-value"] <= 0.05)
        .groupby("Query_ID")["significant"]
        .sum()
        .astype(int)
        .rename("n_significant_q_le_0.05")
    )
    top = top.merge(
        significant_counts, left_on="Query_ID", right_index=True, how="left"
    )
    top["top_hit_significant_q_le_0.05"] = top["q-value"] <= 0.05
    top.to_csv(
        out_root / f"{run_name}_top_hits.tsv", sep="\t", index=False
    )
    return table, top


def candidate_consistency(out_root, comparison_path, val_top, test_top):
    comparison = pd.read_csv(comparison_path, sep="\t")
    val_columns = val_top[
        [
            "Query_ID",
            "Target_ID",
            "q-value",
            "p-value",
            "Overlap",
            "Orientation",
            "n_significant_q_le_0.05",
        ]
    ].rename(
        columns={
            "Query_ID": "validation_pattern",
            "Target_ID": "validation_top_tf",
            "q-value": "validation_top_q",
            "p-value": "validation_top_p",
            "Overlap": "validation_top_overlap",
            "Orientation": "validation_top_orientation",
            "n_significant_q_le_0.05": "validation_n_significant_tf_hits",
        }
    )
    test_columns = test_top[
        [
            "Query_ID",
            "Target_ID",
            "q-value",
            "p-value",
            "Overlap",
            "Orientation",
            "n_significant_q_le_0.05",
        ]
    ].rename(
        columns={
            "Query_ID": "best_test_pattern",
            "Target_ID": "test_top_tf",
            "q-value": "test_top_q",
            "p-value": "test_top_p",
            "Overlap": "test_top_overlap",
            "Orientation": "test_top_orientation",
            "n_significant_q_le_0.05": "test_n_significant_tf_hits",
        }
    )
    result = comparison.merge(
        val_columns, on="validation_pattern", how="left"
    ).merge(test_columns, on="best_test_pattern", how="left")
    result["same_top_tf_validation_test"] = (
        result["validation_top_tf"] == result["test_top_tf"]
    )
    result.to_csv(
        out_root / "validation_test_top_tf_consistency_primary.tsv",
        sep="\t",
        index=False,
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--comparison-tsv", type=Path, required=True)
    args = parser.parse_args()

    all_tables = []
    top_tables = {}
    for run_name, (split_name, database_name) in RUNS.items():
        table, top = summarize_run(
            run_name, split_name, database_name, args.out_root
        )
        all_tables.append(table)
        top_tables[run_name] = top

    pd.concat(all_tables, ignore_index=True).to_csv(
        args.out_root / "all_tomtom_matches_combined.tsv",
        sep="\t",
        index=False,
    )
    consistency = candidate_consistency(
        args.out_root,
        args.comparison_tsv,
        top_tables["validation_confirmed_strong"],
        top_tables["test_confirmed_strong"],
    )
    qc = {
        "status": "pass",
        "tomtom_runs": list(RUNS),
        "q_value_threshold_for_interpretation": 0.05,
        "validation_primary_queries_with_significant_top_hit": int(
            top_tables["validation_confirmed_strong"][
                "top_hit_significant_q_le_0.05"
            ].sum()
        ),
        "test_primary_queries_with_significant_top_hit": int(
            top_tables["test_confirmed_strong"][
                "top_hit_significant_q_le_0.05"
            ].sum()
        ),
        "validation_test_pairs_with_same_top_tf": int(
            consistency["same_top_tf_validation_test"].sum()
        ),
        "n_validation_test_pairs": int(len(consistency)),
        "interpretation_warning": (
            "Tomtom motif similarity identifies candidate TFs and does not "
            "demonstrate in-vivo binding or causal regulation."
        ),
    }
    (args.out_root / "tomtom_summary_qc.json").write_text(
        json.dumps(qc, indent=2)
    )
    print(json.dumps(qc, indent=2))


if __name__ == "__main__":
    main()
