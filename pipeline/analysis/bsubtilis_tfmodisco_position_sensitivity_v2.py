#!/usr/bin/env python3
"""Position-definition sensitivity analysis for TF-MoDISco replication."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


ALLOWED_ROOT = Path("/data/szhao_data/03_Bacterial/species/bsubtilis")
INPUTS = {
    "ecoli": {
        "species_label": "Escherichia coli K-12 MG1655",
        "validation_h5": Path(
            "/data/szhao_data/03_Bacterial/results/model_cnn/seqonly201_strict500_seed42_v1/"
            "tfmodisco_validation_discovery_v2/validation_discovery_modisco_results.h5"
        ),
        "test_h5": Path(
            "/data/szhao_data/03_Bacterial/results/model_cnn/seqonly201_strict500_seed42_v1/"
            "tfmodisco_test_confirmation_v1/test_confirmation_modisco_results.h5"
        ),
        "best_table": Path(
            "/data/szhao_data/03_Bacterial/results/model_cnn/seqonly201_strict500_seed42_v1/"
            "tfmodisco_validation_test_comparison_v1/validation_motif_test_confirmation_summary.tsv"
        ),
        "expected_validation_patterns": 9,
        "expected_test_patterns": 7,
        "expected_strict_confirmed": 8,
        "sha256": {
            "validation_h5": "f2b98f4251016b63452d10eceb0031bfd03aa0fe11c74effae190d39e38e950b",
            "test_h5": "76e3994b0c4db7ed7d90d15ab9127595a34a07681693d9a8613d60707771cbcd",
            "best_table": "24366f99113e1392e71b4920f421e2c5dd24e050ee159014af096af12eec8acd",
        },
    },
    "bsubtilis": {
        "species_label": "Bacillus subtilis 168",
        "validation_h5": Path(
            "/data/szhao_data/03_Bacterial/species/bsubtilis/results/model_cnn/"
            "seqonly201_strict500_seed42_v1/tfmodisco_validation_discovery_v1/"
            "validation_discovery_modisco_results.h5"
        ),
        "test_h5": Path(
            "/data/szhao_data/03_Bacterial/species/bsubtilis/results/model_cnn/"
            "seqonly201_strict500_seed42_v1/tfmodisco_test_confirmation_v1/"
            "test_confirmation_modisco_results.h5"
        ),
        "best_table": Path(
            "/data/szhao_data/03_Bacterial/species/bsubtilis/results/model_cnn/"
            "seqonly201_strict500_seed42_v1/tfmodisco_validation_test_comparison_v1/"
            "validation_motif_test_confirmation_summary.tsv"
        ),
        "expected_validation_patterns": 11,
        "expected_test_patterns": 7,
        "expected_strict_confirmed": 10,
        "sha256": {
            "validation_h5": "b00b45d6388eb845d1bff908ac0e44e9e2be7a8bdbfd09d2b3cd7c08df9f432d",
            "test_h5": "c6c5db920c09d7bbb27e5a2dd0563c9c9a6bda2c76923bfdb3801c899bb041cd",
            "best_table": "f4e7fb45dd00d32528790dd5753db18a095a43a07240e80a082e67aa9eed410e",
        },
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--final-outdir", required=True, type=Path)
    parser.add_argument("--slurm-job-id", required=True)
    return parser.parse_args()


def ensure_within_bsubtilis(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    root = ALLOWED_ROOT.resolve(strict=True)
    if resolved != root and root not in resolved.parents:
        raise SystemExit(f"Refusing out-of-scope output path: {resolved}")
    return resolved


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def numeric_pattern_sort(name: str) -> int:
    return int(name.rsplit("_", 1)[1])


def load_position_features(path: Path) -> dict[str, dict]:
    features = {}
    with h5py.File(path, "r") as handle:
        if int(handle.attrs["window_size"]) != 201:
            raise SystemExit(f"Unexpected TF-MoDISco window size in {path}")
        if "pos_patterns" not in handle:
            raise SystemExit(f"No positive patterns in {path}")
        for name in sorted(handle["pos_patterns"], key=numeric_pattern_sort):
            group = handle["pos_patterns"][name]
            contribution = group["contrib_scores"][...].astype(float)
            seqlets = group["seqlets"]
            starts = seqlets["start"][...].astype(int)
            ends = seqlets["end"][...].astype(int)
            if not (
                contribution.ndim == 2
                and contribution.shape[1] == 4
                and np.isfinite(contribution).all()
                and len(starts) == len(ends) > 0
            ):
                raise SystemExit(f"Invalid pattern position input: {path} {name}")
            median_start = int(np.rint(np.median(starts)))
            relative_positions = median_start + np.arange(contribution.shape[0]) - 100
            absolute_profile = np.abs(contribution).sum(axis=1)
            informative = np.flatnonzero(
                absolute_profile >= 0.30 * absolute_profile.max()
            )
            peak_indices = np.flatnonzero(
                np.isclose(
                    absolute_profile,
                    absolute_profile.max(),
                    rtol=1e-12,
                    atol=1e-15,
                )
            )
            core_start = int(relative_positions[informative[0]])
            core_end = int(relative_positions[informative[-1]])
            core_center = float((core_start + core_end) / 2.0)
            peak_position = float(np.median(relative_positions[peak_indices]))
            seqlet_midpoint = float(np.median((starts + ends) / 2.0 - 100.0))
            features[name] = {
                "seqlet_window_midpoint": seqlet_midpoint,
                "informative_core_start": core_start,
                "informative_core_end": core_end,
                "informative_core_center": core_center,
                "absolute_contribution_peak_position": peak_position,
            }
    return features


def analyse_species(key: str, config: dict, outdir: Path) -> tuple[pd.DataFrame, dict]:
    observed_hashes = {
        "validation_h5": sha256(config["validation_h5"]),
        "test_h5": sha256(config["test_h5"]),
        "best_table": sha256(config["best_table"]),
    }
    if observed_hashes != config["sha256"]:
        raise SystemExit(
            f"Input hash mismatch for {key}: expected {config['sha256']}, got {observed_hashes}"
        )
    validation = load_position_features(config["validation_h5"])
    test = load_position_features(config["test_h5"])
    table = pd.read_csv(config["best_table"], sep="\t")
    if len(validation) != config["expected_validation_patterns"]:
        raise SystemExit(f"Unexpected validation pattern count for {key}")
    if len(test) != config["expected_test_patterns"]:
        raise SystemExit(f"Unexpected test pattern count for {key}")
    if len(table) != config["expected_validation_patterns"]:
        raise SystemExit(f"Unexpected best-match table rows for {key}")

    rows = []
    for record in table.to_dict("records"):
        val_name = record["validation_pattern"]
        test_name = record["best_test_pattern"]
        val = validation[val_name]
        tst = test[test_name]
        if not np.isclose(
            float(record["validation_median_midpoint"]),
            val["seqlet_window_midpoint"],
        ):
            raise SystemExit(f"Validation midpoint mismatch for {key} {val_name}")
        if not np.isclose(
            float(record["test_median_midpoint"]),
            tst["seqlet_window_midpoint"],
        ):
            raise SystemExit(f"Test midpoint mismatch for {key} {test_name}")

        sequence_orientation_pass = bool(
            float(record["tomtom_bh_q"]) <= 0.05
            and str(record["tomtom_strand"]) == "+"
        )
        midpoint_difference = abs(
            val["seqlet_window_midpoint"] - tst["seqlet_window_midpoint"]
        )
        core_center_difference = abs(
            val["informative_core_center"] - tst["informative_core_center"]
        )
        peak_difference = abs(
            val["absolute_contribution_peak_position"]
            - tst["absolute_contribution_peak_position"]
        )
        overlap_start = max(
            val["informative_core_start"], tst["informative_core_start"]
        )
        overlap_end = min(
            val["informative_core_end"], tst["informative_core_end"]
        )
        overlap_bp = max(0, overlap_end - overlap_start + 1)
        union_start = min(
            val["informative_core_start"], tst["informative_core_start"]
        )
        union_end = max(
            val["informative_core_end"], tst["informative_core_end"]
        )
        union_bp = union_end - union_start + 1
        legacy_recomputed = bool(
            sequence_orientation_pass and midpoint_difference <= 5
        )
        legacy_from_table = bool(record["independently_confirmed"])
        if legacy_recomputed != legacy_from_table:
            raise SystemExit(f"Legacy rule mismatch for {key} {val_name}")
        core_center_confirmed = bool(
            sequence_orientation_pass and core_center_difference <= 5
        )
        contribution_peak_confirmed = bool(
            sequence_orientation_pass and peak_difference <= 5
        )
        feature_position_confirmed = bool(
            core_center_confirmed and contribution_peak_confirmed
        )
        rows.append(
            {
                "species": config["species_label"],
                "validation_pattern": val_name,
                "best_test_pattern": test_name,
                "tomtom_bh_q": float(record["tomtom_bh_q"]),
                "tomtom_strand": str(record["tomtom_strand"]),
                "pause_aligned_contribution_pearson": float(
                    record["pause_aligned_contribution_pearson"]
                ),
                "validation_seqlet_window_midpoint": val[
                    "seqlet_window_midpoint"
                ],
                "test_seqlet_window_midpoint": tst["seqlet_window_midpoint"],
                "seqlet_window_midpoint_difference": midpoint_difference,
                "validation_core_start": val["informative_core_start"],
                "validation_core_end": val["informative_core_end"],
                "validation_core_center": val["informative_core_center"],
                "test_core_start": tst["informative_core_start"],
                "test_core_end": tst["informative_core_end"],
                "test_core_center": tst["informative_core_center"],
                "core_center_difference": core_center_difference,
                "core_interval_overlap_bp": overlap_bp,
                "core_interval_jaccard": float(overlap_bp / union_bp),
                "validation_contribution_peak_position": val[
                    "absolute_contribution_peak_position"
                ],
                "test_contribution_peak_position": tst[
                    "absolute_contribution_peak_position"
                ],
                "contribution_peak_difference": peak_difference,
                "legacy_strict_midpoint_confirmed": legacy_from_table,
                "sensitivity_core_center_confirmed": core_center_confirmed,
                "sensitivity_contribution_peak_confirmed": contribution_peak_confirmed,
                "sensitivity_both_feature_positions_confirmed": feature_position_confirmed,
                "strict_failed_but_feature_sensitivity_passed": bool(
                    not legacy_from_table and feature_position_confirmed
                ),
            }
        )

    result = pd.DataFrame(rows)
    strict_count = int(result["legacy_strict_midpoint_confirmed"].sum())
    if strict_count != config["expected_strict_confirmed"]:
        raise SystemExit(f"Unexpected strict confirmation count for {key}")
    output_table = outdir / f"{key}_position_sensitivity.tsv"
    result.to_csv(output_table, sep="\t", index=False)
    summary = {
        "species_key": key,
        "species": config["species_label"],
        "validation_patterns": int(len(result)),
        "test_patterns": int(len(test)),
        "legacy_strict_midpoint_confirmed": strict_count,
        "sensitivity_core_center_confirmed": int(
            result["sensitivity_core_center_confirmed"].sum()
        ),
        "sensitivity_contribution_peak_confirmed": int(
            result["sensitivity_contribution_peak_confirmed"].sum()
        ),
        "sensitivity_both_feature_positions_confirmed": int(
            result["sensitivity_both_feature_positions_confirmed"].sum()
        ),
        "strict_failed_but_feature_sensitivity_passed": result.loc[
            result["strict_failed_but_feature_sensitivity_passed"],
            "validation_pattern",
        ].tolist(),
        "input_sha256": observed_hashes,
        "output_table": str(output_table),
    }
    return result, summary


def main() -> None:
    args = parse_args()
    workdir = ensure_within_bsubtilis(args.workdir)
    final_outdir = ensure_within_bsubtilis(args.final_outdir)
    if final_outdir.exists() or final_outdir.is_symlink():
        raise SystemExit(f"Final output already exists: {final_outdir}")
    if workdir.exists() or workdir.is_symlink():
        raise SystemExit(f"Work directory already exists: {workdir}")
    for config in INPUTS.values():
        for field in ("validation_h5", "test_h5", "best_table"):
            path = config[field]
            if not path.is_file() or path.is_symlink():
                raise SystemExit(f"Missing, non-file, or symlink input: {path}")

    workdir.mkdir(parents=False, exist_ok=False)
    summaries = []
    for key, config in INPUTS.items():
        _, summary = analyse_species(key, config, workdir)
        summaries.append(summary)
    summary_table = pd.DataFrame(
        [
            {
                key: value
                for key, value in summary.items()
                if key not in {"input_sha256", "output_table"}
            }
            for summary in summaries
        ]
    )
    summary_table.to_csv(
        workdir / "position_sensitivity_summary.tsv", sep="\t", index=False
    )
    qc = {
        "status": "pass",
        "slurm_job_id": args.slurm_job_id,
        "purpose": (
            "Distinguish true pause-relative position discordance from independent 50 bp seqlet-window placement differences."
        ),
        "primary_rule_unchanged": True,
        "primary_rule": (
            "Tomtom-lite BH-q <= 0.05, same transcript orientation, and absolute difference in median 50 bp seqlet-window midpoint <= 5 bp."
        ),
        "sensitivity_core_rule": (
            "Same sequence/orientation rule and <=5 bp difference in the center of the informative contribution core; core is first-to-last position with absolute CWM >=30% of pattern maximum."
        ),
        "sensitivity_peak_rule": (
            "Same sequence/orientation rule and <=5 bp difference in the maximum absolute contribution position."
        ),
        "conservative_feature_sensitivity_rule": (
            "Both the core-center and contribution-peak sensitivity rules must pass."
        ),
        "threshold_not_changed": "5 bp for primary and both sensitivity position metrics",
        "species_results": summaries,
    }
    (workdir / "position_sensitivity_qc.json").write_text(
        json.dumps(qc, indent=2) + "\n", encoding="utf-8"
    )
    methods_note = (
        "# TF-MoDISco validation-test position sensitivity v2\n\n"
        "The original midpoint-based confirmation remains the primary result. "
        "This sensitivity analysis changes only the positional summary, not the "
        "Tomtom match, BH correction, strand requirement, best-match assignment, "
        "or 5 bp tolerance. It evaluates whether independent TF-MoDISco runs placed "
        "the same pause-aligned contribution feature within different 50 bp seqlet windows.\n"
    )
    (workdir / "METHODS_NOTE.md").write_text(methods_note, encoding="utf-8")
    print(json.dumps(qc, indent=2), flush=True)

    output_hashes = {}
    for path in sorted(workdir.iterdir()):
        if path.is_file():
            output_hashes[path.name] = sha256(path)
    manifest = {
        "status": "pass",
        "output_sha256_before_manifest_and_marker": output_hashes,
    }
    (workdir / "position_sensitivity_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (workdir / "POSITION_SENSITIVITY_COMPLETE").write_text(
        "PASS\n", encoding="utf-8"
    )
    os.replace(workdir, final_outdir)
    print("TFMODISCO_POSITION_SENSITIVITY_V2_DONE", flush=True)
    print(f"output_dir\t{final_outdir}", flush=True)


if __name__ == "__main__":
    main()
