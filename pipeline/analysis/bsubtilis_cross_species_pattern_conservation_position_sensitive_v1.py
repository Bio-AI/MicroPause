#!/usr/bin/env python3
"""Position-sensitive E. coli versus B. subtilis TF-MoDISco pattern matching."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import h5py
from memelite.tomtom import tomtom
import numpy as np
import pandas as pd


BASE = Path("/data/szhao_data/03_Bacterial")
BSUB_BASE = BASE / "species/bsubtilis"
OUTROOT = BSUB_BASE / "results/cross_species_cnn_interpretation"
FINAL_NAME = "pattern_conservation_position_sensitive_v1"
WORK_NAME = FINAL_NAME + ".work"
BASES = np.array(["A", "C", "G", "T"])
PRIMARY_POSITION_TOLERANCE_BP = 5.0

INPUTS = {
    "ecoli": {
        "species_label": "Escherichia coli K-12 MG1655",
        "validation_h5": (
            BASE
            / "results/model_cnn/seqonly201_strict500_seed42_v1"
            / "tfmodisco_validation_discovery_v2/validation_discovery_modisco_results.h5"
        ),
        "test_h5": (
            BASE
            / "results/model_cnn/seqonly201_strict500_seed42_v1"
            / "tfmodisco_test_confirmation_v1/test_confirmation_modisco_results.h5"
        ),
        "within_species_confirmation": (
            BASE
            / "results/model_cnn/seqonly201_strict500_seed42_v1"
            / "tfmodisco_validation_test_comparison_v1"
            / "validation_motif_test_confirmation_summary.tsv"
        ),
        "expected_validation_patterns": 9,
        "expected_test_patterns": 7,
        "sha256": {
            "validation_h5": "f2b98f4251016b63452d10eceb0031bfd03aa0fe11c74effae190d39e38e950b",
            "test_h5": "76e3994b0c4db7ed7d90d15ab9127595a34a07681693d9a8613d60707771cbcd",
            "within_species_confirmation": "24366f99113e1392e71b4920f421e2c5dd24e050ee159014af096af12eec8acd",
        },
    },
    "bsubtilis": {
        "species_label": "Bacillus subtilis 168",
        "validation_h5": (
            BSUB_BASE
            / "results/model_cnn/seqonly201_strict500_seed42_v1"
            / "tfmodisco_validation_discovery_v1/validation_discovery_modisco_results.h5"
        ),
        "test_h5": (
            BSUB_BASE
            / "results/model_cnn/seqonly201_strict500_seed42_v1"
            / "tfmodisco_test_confirmation_v1/test_confirmation_modisco_results.h5"
        ),
        "within_species_confirmation": (
            BSUB_BASE
            / "results/model_cnn/seqonly201_strict500_seed42_v1"
            / "tfmodisco_validation_test_comparison_v1"
            / "validation_motif_test_confirmation_summary.tsv"
        ),
        "expected_validation_patterns": 11,
        "expected_test_patterns": 7,
        "sha256": {
            "validation_h5": "b00b45d6388eb845d1bff908ac0e44e9e2be7a8bdbfd09d2b3cd7c08df9f432d",
            "test_h5": "c6c5db920c09d7bbb27e5a2dd0563c9c9a6bda2c76923bfdb3801c899bb041cd",
            "within_species_confirmation": "f4e7fb45dd00d32528790dd5753db18a095a43a07240e80a082e67aa9eed410e",
        },
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_tsv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, sep="\t", index=False)
    os.replace(temporary, path)


def atomic_json(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def numeric_pattern_sort(name: str) -> int:
    return int(name.rsplit("_", 1)[1])


def validate_inputs() -> dict:
    observed = {}
    for species, config in INPUTS.items():
        observed[species] = {}
        for key in ("validation_h5", "test_h5", "within_species_confirmation"):
            path = config[key]
            if not path.is_file() or path.is_symlink():
                raise RuntimeError(f"Missing, non-file, or symlink input: {path}")
            observed_hash = sha256(path)
            if observed_hash != config["sha256"][key]:
                raise RuntimeError(
                    f"Input SHA256 changed for {species} {key}: {observed_hash}"
                )
            observed[species][key] = observed_hash
    return observed


def load_patterns(path: Path) -> list[dict]:
    patterns = []
    with h5py.File(path, "r") as handle:
        if int(handle.attrs["window_size"]) != 201:
            raise RuntimeError(f"Unexpected window size in {path}")
        if "pos_patterns" not in handle:
            raise RuntimeError(f"No positive patterns in {path}")
        for name in sorted(handle["pos_patterns"].keys(), key=numeric_pattern_sort):
            group = handle["pos_patterns"][name]
            probability = group["sequence"][...].astype(float)
            contribution = group["contrib_scores"][...].astype(float)
            seqlets = group["seqlets"]
            starts = seqlets["start"][...].astype(int)
            ends = seqlets["end"][...].astype(int)
            n_seqlets = int(np.ravel(seqlets["n_seqlets"][...])[0])
            if not (
                probability.ndim == contribution.ndim == 2
                and probability.shape == contribution.shape
                and probability.shape[1] == 4
                and np.isfinite(probability).all()
                and np.isfinite(contribution).all()
                and len(starts) == len(ends) == n_seqlets > 0
            ):
                raise RuntimeError(f"Invalid pattern arrays: {path} {name}")
            median_start = int(np.rint(np.median(starts)))
            relative_positions = median_start + np.arange(len(probability)) - 100
            midpoint = float(np.median((starts + ends) / 2.0 - 100.0))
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
            if len(informative) == 0 or len(peak_indices) == 0:
                raise RuntimeError(f"No informative positions: {path} {name}")
            core_start = int(relative_positions[informative[0]])
            core_end = int(relative_positions[informative[-1]])
            consensus = "".join(BASES[np.argmax(probability, axis=1)])
            core_consensus = consensus[informative[0] : informative[-1] + 1]
            patterns.append(
                {
                    "name": name,
                    "probability": probability,
                    "contribution": contribution,
                    "relative_positions": relative_positions,
                    "n_seqlets": n_seqlets,
                    "median_midpoint": midpoint,
                    "core_start": core_start,
                    "core_end": core_end,
                    "core_center": float((core_start + core_end) / 2.0),
                    "peak_position": float(np.median(relative_positions[peak_indices])),
                    "core_consensus": core_consensus,
                }
            )
    return patterns


def bh_adjust(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def as_bool(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise RuntimeError(f"Cannot parse boolean value: {value!r}")


def position_metrics(left: dict, right: dict) -> dict:
    midpoint_difference = abs(left["median_midpoint"] - right["median_midpoint"])
    core_center_difference = abs(left["core_center"] - right["core_center"])
    peak_difference = abs(left["peak_position"] - right["peak_position"])
    overlap_start = max(left["core_start"], right["core_start"])
    overlap_end = min(left["core_end"], right["core_end"])
    overlap_bp = max(0, overlap_end - overlap_start + 1)
    union_start = min(left["core_start"], right["core_start"])
    union_end = max(left["core_end"], right["core_end"])
    union_bp = union_end - union_start + 1
    return {
        "absolute_midpoint_difference": midpoint_difference,
        "absolute_core_center_difference": core_center_difference,
        "absolute_contribution_peak_difference": peak_difference,
        "core_interval_overlap_bp": overlap_bp,
        "core_interval_jaccard": float(overlap_bp / union_bp),
    }


def pause_aligned_similarity(left: dict, right: dict) -> tuple[float, float]:
    start = min(left["core_start"], right["core_start"])
    end = max(left["core_end"], right["core_end"])
    positions = np.arange(start, end + 1)

    def select(pattern: dict, field: str) -> np.ndarray:
        lookup = {
            int(position): row
            for position, row in zip(pattern["relative_positions"], pattern[field])
        }
        missing = [int(position) for position in positions if int(position) not in lookup]
        if missing:
            raise RuntimeError(
                f"Pause-alignment positions missing for {pattern['name']}: {missing}"
            )
        return np.vstack([lookup[int(position)] for position in positions])

    left_probability = select(left, "probability")
    right_probability = select(right, "probability")
    left_contribution = select(left, "contribution")
    right_contribution = select(right, "contribution")
    sequence_left = (left_probability - 0.25).ravel()
    sequence_right = (right_probability - 0.25).ravel()
    denominator = np.linalg.norm(sequence_left) * np.linalg.norm(sequence_right)
    sequence_cosine = (
        float(np.dot(sequence_left, sequence_right) / denominator)
        if denominator > 0
        else float("nan")
    )
    contribution_left = left_contribution.ravel()
    contribution_right = right_contribution.ravel()
    contribution_pearson = (
        float(np.corrcoef(contribution_left, contribution_right)[0, 1])
        if np.std(contribution_left) > 0 and np.std(contribution_right) > 0
        else float("nan")
    )
    return sequence_cosine, contribution_pearson


def compare_pattern_sets(
    ecoli_patterns: list[dict],
    bsub_patterns: list[dict],
    layer: str,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    ecoli_pfms = [pattern["probability"].T for pattern in ecoli_patterns]
    bsub_pfms = [pattern["probability"].T for pattern in bsub_patterns]
    p_values, scores, offsets, overlaps, strands = tomtom(
        ecoli_pfms,
        bsub_pfms,
        n_nearest=None,
        reverse_complement=True,
        n_jobs=1,
    )
    q_values = bh_adjust(p_values.ravel()).reshape(p_values.shape)
    ecoli_best_bsub = np.argmin(p_values, axis=1)
    bsub_best_ecoli = np.argmin(p_values, axis=0)
    rows = []
    for ecoli_index, ecoli_pattern in enumerate(ecoli_patterns):
        for bsub_index, bsub_pattern in enumerate(bsub_patterns):
            sequence_cosine, contribution_pearson = pause_aligned_similarity(
                ecoli_pattern, bsub_pattern
            )
            metrics = position_metrics(ecoli_pattern, bsub_pattern)
            strand = "+" if int(strands[ecoli_index, bsub_index]) == 0 else "-"
            sequence_orientation_pass = bool(
                q_values[ecoli_index, bsub_index] <= 0.05 and strand == "+"
            )
            primary_position_pass = bool(
                metrics["absolute_midpoint_difference"]
                <= PRIMARY_POSITION_TOLERANCE_BP
            )
            core_center_sensitivity_pass = bool(
                metrics["absolute_core_center_difference"]
                <= PRIMARY_POSITION_TOLERANCE_BP
            )
            peak_sensitivity_pass = bool(
                metrics["absolute_contribution_peak_difference"]
                <= PRIMARY_POSITION_TOLERANCE_BP
            )
            reciprocal = bool(
                ecoli_best_bsub[ecoli_index] == bsub_index
                and bsub_best_ecoli[bsub_index] == ecoli_index
            )
            primary_cross_match = bool(
                sequence_orientation_pass and primary_position_pass
            )
            rows.append(
                {
                    "layer": layer,
                    "ecoli_pattern": ecoli_pattern["name"],
                    "bsubtilis_pattern": bsub_pattern["name"],
                    "ecoli_n_seqlets": ecoli_pattern["n_seqlets"],
                    "bsubtilis_n_seqlets": bsub_pattern["n_seqlets"],
                    "ecoli_core_consensus": ecoli_pattern["core_consensus"],
                    "bsubtilis_core_consensus": bsub_pattern["core_consensus"],
                    "tomtom_p": float(p_values[ecoli_index, bsub_index]),
                    "tomtom_bh_q": float(q_values[ecoli_index, bsub_index]),
                    "tomtom_score": float(scores[ecoli_index, bsub_index]),
                    "tomtom_offset": int(offsets[ecoli_index, bsub_index]),
                    "tomtom_overlap": int(overlaps[ecoli_index, bsub_index]),
                    "tomtom_strand": strand,
                    "pause_aligned_sequence_cosine": sequence_cosine,
                    "pause_aligned_contribution_pearson": contribution_pearson,
                    "ecoli_median_midpoint": ecoli_pattern["median_midpoint"],
                    "bsubtilis_median_midpoint": bsub_pattern["median_midpoint"],
                    "ecoli_core_center": ecoli_pattern["core_center"],
                    "bsubtilis_core_center": bsub_pattern["core_center"],
                    "ecoli_contribution_peak": ecoli_pattern["peak_position"],
                    "bsubtilis_contribution_peak": bsub_pattern["peak_position"],
                    **metrics,
                    "sequence_orientation_pass": sequence_orientation_pass,
                    "primary_midpoint_position_pass": primary_position_pass,
                    "sensitivity_core_center_pass": core_center_sensitivity_pass,
                    "sensitivity_contribution_peak_pass": peak_sensitivity_pass,
                    "sensitivity_both_feature_positions_pass": bool(
                        core_center_sensitivity_pass and peak_sensitivity_pass
                    ),
                    "primary_cross_species_match": primary_cross_match,
                    "reciprocal_best_sequence_match": reciprocal,
                    "reciprocal_primary_conserved_candidate": bool(
                        primary_cross_match and reciprocal
                    ),
                    "contribution_pearson_positive": bool(contribution_pearson > 0),
                    "contribution_pearson_ge_0_5": bool(contribution_pearson >= 0.5),
                }
            )
    table = pd.DataFrame(rows)
    if len(table) != len(ecoli_patterns) * len(bsub_patterns):
        raise RuntimeError(f"Pairwise table size mismatch for {layer}")
    return table, ecoli_best_bsub, bsub_best_ecoli


def best_match_tables(
    pair_table: pd.DataFrame,
    ecoli_patterns: list[dict],
    bsub_patterns: list[dict],
    ecoli_best_bsub: np.ndarray,
    bsub_best_ecoli: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ecoli_rows = []
    for ecoli_index, ecoli_pattern in enumerate(ecoli_patterns):
        bsub_pattern = bsub_patterns[int(ecoli_best_bsub[ecoli_index])]
        record = pair_table.loc[
            pair_table["ecoli_pattern"].eq(ecoli_pattern["name"])
            & pair_table["bsubtilis_pattern"].eq(bsub_pattern["name"])
        ].iloc[0].to_dict()
        record["query_species"] = "ecoli"
        record["query_pattern"] = ecoli_pattern["name"]
        record["best_target_pattern"] = bsub_pattern["name"]
        ecoli_rows.append(record)
    bsub_rows = []
    for bsub_index, bsub_pattern in enumerate(bsub_patterns):
        ecoli_pattern = ecoli_patterns[int(bsub_best_ecoli[bsub_index])]
        record = pair_table.loc[
            pair_table["ecoli_pattern"].eq(ecoli_pattern["name"])
            & pair_table["bsubtilis_pattern"].eq(bsub_pattern["name"])
        ].iloc[0].to_dict()
        record["query_species"] = "bsubtilis"
        record["query_pattern"] = bsub_pattern["name"]
        record["best_target_pattern"] = ecoli_pattern["name"]
        bsub_rows.append(record)
    return pd.DataFrame(ecoli_rows), pd.DataFrame(bsub_rows)


def build_reciprocal_confirmation(
    validation_pairs: pd.DataFrame,
    test_pairs: pd.DataFrame,
    ecoli_within: pd.DataFrame,
    bsub_within: pd.DataFrame,
) -> pd.DataFrame:
    candidates = validation_pairs.loc[
        validation_pairs["reciprocal_primary_conserved_candidate"]
    ].copy()
    ecoli_lookup = ecoli_within.set_index("validation_pattern")
    bsub_lookup = bsub_within.set_index("validation_pattern")
    rows = []
    for record in candidates.to_dict("records"):
        ecoli_validation = record["ecoli_pattern"]
        bsub_validation = record["bsubtilis_pattern"]
        ecoli_member = ecoli_lookup.loc[ecoli_validation]
        bsub_member = bsub_lookup.loc[bsub_validation]
        ecoli_test = str(ecoli_member["best_test_pattern"])
        bsub_test = str(bsub_member["best_test_pattern"])
        test_record = test_pairs.loc[
            test_pairs["ecoli_pattern"].eq(ecoli_test)
            & test_pairs["bsubtilis_pattern"].eq(bsub_test)
        ]
        if len(test_record) != 1:
            raise RuntimeError(
                f"Mapped test pair missing or duplicated: {ecoli_test}, {bsub_test}"
            )
        test_record = test_record.iloc[0]
        both_members_confirmed = bool(
            as_bool(ecoli_member["independently_confirmed"])
            and as_bool(bsub_member["independently_confirmed"])
        )
        mapped_test_match = bool(test_record["primary_cross_species_match"])
        mapped_test_reciprocal = bool(
            test_record["reciprocal_best_sequence_match"]
        )
        strong_replication = bool(
            both_members_confirmed and mapped_test_match and mapped_test_reciprocal
        )
        rows.append(
            {
                **record,
                "mapped_ecoli_test_pattern": ecoli_test,
                "mapped_bsubtilis_test_pattern": bsub_test,
                "ecoli_validation_member_confirmed_within_species": bool(
                    as_bool(ecoli_member["independently_confirmed"])
                ),
                "bsubtilis_validation_member_confirmed_within_species": bool(
                    as_bool(bsub_member["independently_confirmed"])
                ),
                "both_validation_members_confirmed_within_species": both_members_confirmed,
                "mapped_test_tomtom_bh_q": float(test_record["tomtom_bh_q"]),
                "mapped_test_tomtom_strand": str(test_record["tomtom_strand"]),
                "mapped_test_absolute_midpoint_difference": float(
                    test_record["absolute_midpoint_difference"]
                ),
                "mapped_test_pause_aligned_sequence_cosine": float(
                    test_record["pause_aligned_sequence_cosine"]
                ),
                "mapped_test_pause_aligned_contribution_pearson": float(
                    test_record["pause_aligned_contribution_pearson"]
                ),
                "mapped_test_primary_cross_species_match": mapped_test_match,
                "mapped_test_reciprocal_best_sequence_match": mapped_test_reciprocal,
                "strong_cross_species_test_replication": strong_replication,
            }
        )
    return pd.DataFrame(rows)


def classify_validation_patterns(
    ecoli_patterns: list[dict],
    bsub_patterns: list[dict],
    reciprocal_confirmation: pd.DataFrame,
) -> pd.DataFrame:
    validation_candidates = set()
    strong = set()
    for row in reciprocal_confirmation.to_dict("records"):
        pair = (row["ecoli_pattern"], row["bsubtilis_pattern"])
        validation_candidates.add(("ecoli", pair[0]))
        validation_candidates.add(("bsubtilis", pair[1]))
        if row["strong_cross_species_test_replication"]:
            strong.add(("ecoli", pair[0]))
            strong.add(("bsubtilis", pair[1]))
    rows = []
    for species, patterns in (("ecoli", ecoli_patterns), ("bsubtilis", bsub_patterns)):
        for pattern in patterns:
            key = (species, pattern["name"])
            if key in strong:
                status = "strong_cross_species_test_replicated"
            elif key in validation_candidates:
                status = "validation_reciprocal_conserved_candidate_not_strongly_test_replicated"
            else:
                status = "no_reciprocal_primary_cross_species_counterpart_detected"
            rows.append(
                {
                    "species": species,
                    "validation_pattern": pattern["name"],
                    "n_seqlets": pattern["n_seqlets"],
                    "median_midpoint": pattern["median_midpoint"],
                    "core_consensus": pattern["core_consensus"],
                    "conservation_status": status,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slurm-job-id", required=True)
    args = parser.parse_args()
    final_outdir = OUTROOT / FINAL_NAME
    workdir = OUTROOT / WORK_NAME
    if final_outdir.exists() or final_outdir.is_symlink():
        raise FileExistsError(f"Refusing to overwrite: {final_outdir}")
    if workdir.exists() or workdir.is_symlink():
        raise FileExistsError(f"Refusing existing work directory: {workdir}")
    OUTROOT.mkdir(parents=True, exist_ok=True)
    if OUTROOT.is_symlink():
        raise RuntimeError("Refusing symlink output root")
    observed_hashes = validate_inputs()
    workdir.mkdir(mode=0o750)

    pattern_sets = {}
    within_tables = {}
    for species, config in INPUTS.items():
        pattern_sets[(species, "validation")] = load_patterns(config["validation_h5"])
        pattern_sets[(species, "test")] = load_patterns(config["test_h5"])
        within_tables[species] = pd.read_csv(
            config["within_species_confirmation"], sep="\t"
        )
        if len(pattern_sets[(species, "validation")]) != config["expected_validation_patterns"]:
            raise RuntimeError(f"Unexpected {species} validation pattern count")
        if len(pattern_sets[(species, "test")]) != config["expected_test_patterns"]:
            raise RuntimeError(f"Unexpected {species} test pattern count")
        if len(within_tables[species]) != config["expected_validation_patterns"]:
            raise RuntimeError(f"Unexpected {species} within-species confirmation rows")

    validation_pairs, validation_e_best, validation_b_best = compare_pattern_sets(
        pattern_sets[("ecoli", "validation")],
        pattern_sets[("bsubtilis", "validation")],
        "validation_discovery",
    )
    test_pairs, test_e_best, test_b_best = compare_pattern_sets(
        pattern_sets[("ecoli", "test")],
        pattern_sets[("bsubtilis", "test")],
        "independent_test_confirmation",
    )
    atomic_tsv(validation_pairs, workdir / "validation_cross_species_all_99_pairs.tsv")
    atomic_tsv(test_pairs, workdir / "test_cross_species_all_49_pairs.tsv")

    validation_e_summary, validation_b_summary = best_match_tables(
        validation_pairs,
        pattern_sets[("ecoli", "validation")],
        pattern_sets[("bsubtilis", "validation")],
        validation_e_best,
        validation_b_best,
    )
    test_e_summary, test_b_summary = best_match_tables(
        test_pairs,
        pattern_sets[("ecoli", "test")],
        pattern_sets[("bsubtilis", "test")],
        test_e_best,
        test_b_best,
    )
    atomic_tsv(validation_e_summary, workdir / "validation_ecoli_best_bsubtilis_match.tsv")
    atomic_tsv(validation_b_summary, workdir / "validation_bsubtilis_best_ecoli_match.tsv")
    atomic_tsv(test_e_summary, workdir / "test_ecoli_best_bsubtilis_match.tsv")
    atomic_tsv(test_b_summary, workdir / "test_bsubtilis_best_ecoli_match.tsv")

    reciprocal_confirmation = build_reciprocal_confirmation(
        validation_pairs,
        test_pairs,
        within_tables["ecoli"],
        within_tables["bsubtilis"],
    )
    atomic_tsv(
        reciprocal_confirmation,
        workdir / "reciprocal_validation_candidates_with_test_confirmation.tsv",
    )
    classification = classify_validation_patterns(
        pattern_sets[("ecoli", "validation")],
        pattern_sets[("bsubtilis", "validation")],
        reciprocal_confirmation,
    )
    atomic_tsv(classification, workdir / "validation_pattern_conservation_classification.tsv")

    validation_reciprocal = int(
        validation_pairs["reciprocal_primary_conserved_candidate"].sum()
    )
    test_reciprocal = int(test_pairs["reciprocal_primary_conserved_candidate"].sum())
    strong_replicated = int(
        reciprocal_confirmation["strong_cross_species_test_replication"].sum()
    ) if len(reciprocal_confirmation) else 0
    all_numeric_finite = bool(
        np.isfinite(
            validation_pairs[
                [
                    "tomtom_p", "tomtom_bh_q", "tomtom_score",
                    "pause_aligned_sequence_cosine",
                    "pause_aligned_contribution_pearson",
                    "absolute_midpoint_difference",
                    "absolute_core_center_difference",
                    "absolute_contribution_peak_difference",
                    "core_interval_jaccard",
                ]
            ].to_numpy(dtype=float)
        ).all()
        and np.isfinite(
            test_pairs[
                [
                    "tomtom_p", "tomtom_bh_q", "tomtom_score",
                    "pause_aligned_sequence_cosine",
                    "pause_aligned_contribution_pearson",
                    "absolute_midpoint_difference",
                    "absolute_core_center_difference",
                    "absolute_contribution_peak_difference",
                    "core_interval_jaccard",
                ]
            ].to_numpy(dtype=float)
        ).all()
    )
    qc = {
        "status": "pass" if all_numeric_finite else "fail",
        "slurm_job_id": args.slurm_job_id,
        "purpose": "position-sensitive cross-species comparison of validation-discovered TF-MoDISco patterns with independent test support",
        "ecoli_validation_patterns": len(pattern_sets[("ecoli", "validation")]),
        "bsubtilis_validation_patterns": len(pattern_sets[("bsubtilis", "validation")]),
        "validation_pairwise_tests": len(validation_pairs),
        "ecoli_test_patterns": len(pattern_sets[("ecoli", "test")]),
        "bsubtilis_test_patterns": len(pattern_sets[("bsubtilis", "test")]),
        "test_pairwise_tests": len(test_pairs),
        "multiple_testing": "Benjamini-Hochberg separately across 99 validation pairs and 49 independent-test pairs",
        "primary_cross_species_match_rule": "Tomtom-lite BH-q <= 0.05, same transcript orientation, and absolute median seqlet midpoint difference <= 5 bp",
        "validation_conserved_candidate_rule": "primary cross-species match and reciprocal best sequence match",
        "strong_test_replication_rule": "validation reciprocal candidate; both validation members independently confirmed within species; mapped E. coli-test/B. subtilis-test pair is a primary cross-species match and reciprocal best",
        "test_not_used_to_change_validation_matching": True,
        "position_sensitivity_only": "informative-core center and absolute-contribution peak use the same 5 bp tolerance but do not replace the primary midpoint rule",
        "validation_reciprocal_primary_conserved_pairs": validation_reciprocal,
        "test_reciprocal_primary_conserved_pairs": test_reciprocal,
        "strong_cross_species_test_replicated_validation_pairs": strong_replicated,
        "validation_patterns_strongly_replicated": int(
            classification["conservation_status"].eq(
                "strong_cross_species_test_replicated"
            ).sum()
        ),
        "all_numeric_inputs_finite": all_numeric_finite,
        "input_sha256": observed_hashes,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "h5py_version": h5py.__version__,
    }
    atomic_json(qc, workdir / "cross_species_pattern_conservation_qc.json")
    methods = (
        "# Cross-species TF-MoDISco pattern conservation\n\n"
        "Validation-discovered patterns define the primary cross-species comparison. "
        "Independent test patterns are used only after validation matching is frozen. "
        "Sequence similarity is assessed with Tomtom-lite and BH correction separately "
        "within the validation and test comparison layers. The primary positional rule "
        "uses the median pause-relative seqlet midpoint with an unchanged 5 bp tolerance. "
        "Informative-core center and absolute-contribution peak positions are sensitivity "
        "summaries and do not replace the primary rule.\n"
    )
    (workdir / "METHODS_NOTE.md").write_text(methods)

    if qc["status"] != "pass":
        raise RuntimeError("Cross-species pattern comparison QC failed")
    output_files = [path for path in sorted(workdir.iterdir()) if path.is_file()]
    manifest = {
        "status": "pass",
        "input_sha256": observed_hashes,
        "output_sha256_before_manifest_and_marker": {
            path.name: sha256(path) for path in output_files
        },
    }
    atomic_json(manifest, workdir / "cross_species_pattern_conservation_manifest.json")
    (workdir / "CROSS_SPECIES_PATTERN_CONSERVATION_COMPLETE").write_text("PASS\n")
    os.replace(workdir, final_outdir)
    print("CROSS_SPECIES_PATTERN_CONSERVATION_DONE", flush=True)
    print(json.dumps(qc, indent=2, sort_keys=True), flush=True)
    print(f"output_dir\t{final_outdir}", flush=True)


if __name__ == "__main__":
    main()
