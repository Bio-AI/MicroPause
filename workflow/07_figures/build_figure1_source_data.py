#!/usr/bin/env python3
"""Prepare compact, traceable source tables for the four Figure 1 panels.

This script reads only frozen stage-1 pause-site evidence and frozen strict500
inputs.  It does not call pause sites, select negatives, assign splits, or fit
models.  The output tables are intentionally small so that the final Figure 1
panels can be reconstructed without exposing raw sequencing data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT_DEFAULT = Path("/data/szhao_data/03_xijun")
SPECIES = {
    "ecoli": {"display": "E. coli", "short": "E. coli"},
    "bsubtilis": {"display": "B. subtilis", "short": "B. subtilis"},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path, role: str) -> dict[str, object]:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Required regular file is absent: {path}")
    return {
        "role": role,
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def line_count_without_header(path: Path) -> int:
    with path.open("rb") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


def count_formal_samples(path: Path, species: str) -> int:
    """Count only samples retained in the frozen formal analysis."""
    samples = pd.read_csv(path, sep="\t")
    if species == "ecoli":
        retained = ~samples["Use_note"].fillna("").str.contains("exclude_main", case=False, regex=False)
    else:
        retained = pd.Series(True, index=samples.index)
    count = int(retained.sum())
    expected = {"ecoli": 5, "bsubtilis": 4}[species]
    if count != expected:
        raise ValueError(f"Expected {expected} formal {species} samples, observed {count}")
    return count


def input_paths(root: Path) -> dict[str, Path]:
    pause = root / "05_results" / "01_pause_sites"
    frozen = root / "04_data" / "frozen_inputs"
    return {
        "ecoli_samples": root / "01_metadata" / "samples" / "ecoli_samples.tsv",
        "bsubtilis_samples": root / "01_metadata" / "samples" / "bsubtilis_samples.tsv",
        "ecoli_events": pause / "ecoli" / "consensus_summit" / "ecoli_summit10_l200_d2.support_ge2.events.merged.bed",
        "bsubtilis_events": pause / "bsubtilis" / "consensus_support2" / "bsubtilis_summit10.mapq10.min30.l200.d2.support_ge2.events.merged.bed",
        "ecoli_positive": frozen / "ecoli" / "ecoli_shared_summit_positive201_matched.tsv",
        "bsubtilis_positive": frozen / "bsubtilis" / "bsubtilis_shared_summit_positive201_matched.tsv",
        "ecoli_freeze": frozen / "ecoli" / "splits" / "block50kb_seed42_strict500_frozen" / "freeze_manifest.json",
        "bsubtilis_freeze": frozen / "bsubtilis" / "splits" / "block50kb_seed42_strict500_frozen" / "freeze_manifest.json",
        "gajos": root / "05_results" / "03_interpretation" / "ecoli" / "gajos_sequence_validation" / "published_consensus_position_check.tsv",
    }


def read_events(path: Path) -> pd.DataFrame:
    events = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["chrom", "start", "end", "event_id", "support_count", "strand"],
        dtype={"chrom": str, "event_id": str, "strand": str},
    )
    events["support_count"] = pd.to_numeric(events["support_count"], errors="raise").astype(int)
    if events.empty or (events["support_count"] < 2).any():
        raise ValueError(f"Unexpected support counts in {path}")
    return events


def build_tables(root: Path) -> tuple[dict[str, pd.DataFrame], list[dict[str, object]]]:
    paths = input_paths(root)
    input_manifest = [file_record(path, key) for key, path in paths.items()]

    sample_counts = {
        species: count_formal_samples(paths[f"{species}_samples"], species)
        for species in SPECIES
    }
    events = {
        "ecoli": read_events(paths["ecoli_events"]),
        "bsubtilis": read_events(paths["bsubtilis_events"]),
    }
    positives = {
        "ecoli": line_count_without_header(paths["ecoli_positive"]),
        "bsubtilis": line_count_without_header(paths["bsubtilis_positive"]),
    }
    manifests = {
        species: json.loads(paths[f"{species}_freeze"].read_text(encoding="utf-8"))
        for species in SPECIES
    }

    flow_rows: list[dict[str, object]] = []
    support_rows: list[dict[str, object]] = []
    split_rows: list[dict[str, object]] = []
    for species, descriptor in SPECIES.items():
        manifest = manifests[species]
        event_total = len(events[species])
        frozen_positive = int(manifest.get("strict_label_counts", {}).get("1", 0))
        if frozen_positive == 0:
            frozen_table = root / "04_data" / "frozen_inputs" / species / "splits" / "block50kb_seed42_strict500_frozen"
            frozen_file = next(frozen_table.glob("*.strict500_frozen.tsv"))
            frozen = pd.read_csv(frozen_file, sep="\t", usecols=["y_binary"])
            frozen_positive = int((frozen["y_binary"] == 1).sum())

        flow_rows.extend(
            [
                {"species": species, "display_species": descriptor["display"], "stage": "formal samples", "count": sample_counts[species]},
                {"species": species, "display_species": descriptor["display"], "stage": "support_ge2 events", "count": event_total},
                {"species": species, "display_species": descriptor["display"], "stage": "valid_201bp positives", "count": positives[species]},
                {"species": species, "display_species": descriptor["display"], "stage": "strict500 positives", "count": frozen_positive},
                {"species": species, "display_species": descriptor["display"], "stage": "strict500 rows", "count": int(manifest["strict_rows"])},
            ]
        )

        distribution = events[species]["support_count"].value_counts().sort_index()
        for support_count, n_events in distribution.items():
            support_rows.append(
                {
                    "species": species,
                    "display_species": descriptor["display"],
                    "support_count": int(support_count),
                    "n_events": int(n_events),
                    "percent_of_retained_events": 100.0 * float(n_events) / event_total,
                    "retained_event_total": event_total,
                }
            )

        for split, n_windows in manifest["strict_split_counts"].items():
            split_rows.append(
                {
                    "species": species,
                    "display_species": descriptor["display"],
                    "split": split,
                    "n_windows": int(n_windows),
                    "n_blocks": int(manifest["block_counts"][split]),
                    "strict_distance_bp": int(manifest["strict_distance_bp"]),
                    "observed_min_cross_split_distance_bp": int(manifest["cross_split_min_center_distance_bp"]),
                }
            )

    gajos = pd.read_csv(paths["gajos"], sep="\t")
    gajos = gajos.loc[
        gajos["dataset"].eq("strict500_complete_pairs")
        & gajos["representation"].eq("nontemplate")
        & gajos["significant_direction_supported"].astype(str).str.lower().eq("true")
    ].copy()
    expected_positions = [-10, -3, -2, -1, 1]
    gajos["paper_rnap_position"] = pd.to_numeric(gajos["paper_rnap_position"], errors="raise").astype(int)
    gajos = gajos.set_index("paper_rnap_position").loc[expected_positions].reset_index()
    if len(gajos) != 5:
        raise ValueError("Expected exactly five published nontemplate consensus positions")
    gajos["frequency_difference_percentage_points"] = 100.0 * gajos["frequency_difference"]
    gajos["position_label"] = gajos.apply(
        lambda row: f"RNAP {row['paper_rnap_position']:+d}\n{row['expected_base_group']}", axis=1
    )
    gajos = gajos[
        [
            "paper_rnap_position",
            "summit_relative_position",
            "expected_base_group",
            "position_label",
            "positive_count",
            "negative_count",
            "positive_frequency",
            "negative_frequency",
            "frequency_difference_percentage_points",
            "fisher_bh_q_within_signature",
        ]
    ]

    tables = {
        "f1_1_workflow_source.tsv": pd.DataFrame(flow_rows),
        "f1_2_reproducibility_support_source.tsv": pd.DataFrame(support_rows),
        "f1_3_frozen_split_source.tsv": pd.DataFrame(split_rows),
        "f1_4_external_sequence_validation_source.tsv": gajos,
    }
    return tables, input_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT_DEFAULT)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite source-data directory: {args.output_dir}")
    if not args.project_root.is_dir():
        raise FileNotFoundError(f"Project root is absent: {args.project_root}")

    tables, input_manifest = build_tables(args.project_root)
    args.output_dir.mkdir(parents=True)
    for name, table in tables.items():
        table.to_csv(args.output_dir / name, sep="\t", index=False)
    pd.DataFrame(input_manifest).to_csv(args.output_dir / "figure1_input_manifest.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
