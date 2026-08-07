#!/usr/bin/env python3
"""Core-trimmed, pause-position-aware cross-species TF-MoDISco matching."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from memelite.tomtom import tomtom

import bsubtilis_cross_species_pattern_conservation_position_sensitive_v1 as v1


FINAL_NAME = "pattern_conservation_core_shift_v2"
WORK_NAME = FINAL_NAME + ".work"
MIN_CORE_BP = 6
MIN_ALIGNED_OVERLAP_BP = 6
MAX_PAUSE_SHIFT_BP = 5


def core_mask(pattern: dict) -> np.ndarray:
    return (
        (pattern["relative_positions"] >= pattern["core_start"])
        & (pattern["relative_positions"] <= pattern["core_end"])
    )


def core_length(pattern: dict) -> int:
    return int(core_mask(pattern).sum())


def safe_cosine(left: np.ndarray, right: np.ndarray) -> float:
    left = left.ravel()
    right = right.ravel()
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / denominator) if denominator > 0 else float("nan")


def safe_pearson(left: np.ndarray, right: np.ndarray) -> float:
    left = left.ravel()
    right = right.ravel()
    if np.std(left) == 0 or np.std(right) == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def best_allowed_core_alignment(ecoli: dict, bsub: dict) -> dict:
    ecoli_mask = core_mask(ecoli)
    bsub_mask = core_mask(bsub)
    ecoli_lookup = {
        int(position): index
        for index, position in enumerate(ecoli["relative_positions"])
        if ecoli_mask[index]
    }
    bsub_lookup = {
        int(position): index
        for index, position in enumerate(bsub["relative_positions"])
        if bsub_mask[index]
    }
    candidates = []
    for shift in range(-MAX_PAUSE_SHIFT_BP, MAX_PAUSE_SHIFT_BP + 1):
        matched = [
            (ecoli_index, bsub_lookup[position + shift])
            for position, ecoli_index in ecoli_lookup.items()
            if position + shift in bsub_lookup
        ]
        if len(matched) < MIN_ALIGNED_OVERLAP_BP:
            continue
        ecoli_indices = np.array([pair[0] for pair in matched], dtype=int)
        bsub_indices = np.array([pair[1] for pair in matched], dtype=int)
        sequence_cosine = safe_cosine(
            ecoli["probability"][ecoli_indices] - 0.25,
            bsub["probability"][bsub_indices] - 0.25,
        )
        contribution_pearson = safe_pearson(
            ecoli["contribution"][ecoli_indices],
            bsub["contribution"][bsub_indices],
        )
        if not np.isfinite(sequence_cosine) or not np.isfinite(contribution_pearson):
            continue
        candidates.append(
            {
                "best_pause_shift_bp": int(shift),
                "aligned_core_overlap_bp": int(len(matched)),
                "shift_aligned_core_sequence_cosine": sequence_cosine,
                "shift_aligned_core_contribution_pearson": contribution_pearson,
            }
        )
    if not candidates:
        return {
            "best_pause_shift_bp": np.nan,
            "aligned_core_overlap_bp": 0,
            "shift_aligned_core_sequence_cosine": np.nan,
            "shift_aligned_core_contribution_pearson": np.nan,
        }
    return max(
        candidates,
        key=lambda row: (
            row["shift_aligned_core_sequence_cosine"],
            row["shift_aligned_core_contribution_pearson"],
            row["aligned_core_overlap_bp"],
            -abs(row["best_pause_shift_bp"]),
        ),
    )


def compare_pattern_sets(
    ecoli_patterns: list[dict],
    bsub_patterns: list[dict],
    layer: str,
) -> pd.DataFrame:
    ecoli_testable = [i for i, pattern in enumerate(ecoli_patterns) if core_length(pattern) >= MIN_CORE_BP]
    bsub_testable = [i for i, pattern in enumerate(bsub_patterns) if core_length(pattern) >= MIN_CORE_BP]
    if not ecoli_testable or not bsub_testable:
        raise RuntimeError(f"No testable core-trimmed patterns for {layer}")

    ecoli_pfms = [ecoli_patterns[i]["probability"][core_mask(ecoli_patterns[i])].T for i in ecoli_testable]
    bsub_pfms = [bsub_patterns[i]["probability"][core_mask(bsub_patterns[i])].T for i in bsub_testable]
    p_sub, score_sub, offset_sub, overlap_sub, strand_sub = tomtom(
        ecoli_pfms,
        bsub_pfms,
        n_nearest=None,
        reverse_complement=True,
        n_jobs=1,
    )
    q_sub = v1.bh_adjust(p_sub.ravel()).reshape(p_sub.shape)
    ecoli_sub_index = {original: subset for subset, original in enumerate(ecoli_testable)}
    bsub_sub_index = {original: subset for subset, original in enumerate(bsub_testable)}
    ecoli_best = {
        original: bsub_testable[int(np.argmin(p_sub[subset, :]))]
        for original, subset in ecoli_sub_index.items()
    }
    bsub_best = {
        original: ecoli_testable[int(np.argmin(p_sub[:, subset]))]
        for original, subset in bsub_sub_index.items()
    }

    rows = []
    for ecoli_index, ecoli_pattern in enumerate(ecoli_patterns):
        for bsub_index, bsub_pattern in enumerate(bsub_patterns):
            testable = ecoli_index in ecoli_sub_index and bsub_index in bsub_sub_index
            alignment = best_allowed_core_alignment(ecoli_pattern, bsub_pattern)
            if testable:
                i = ecoli_sub_index[ecoli_index]
                j = bsub_sub_index[bsub_index]
                p_value = float(p_sub[i, j])
                q_value = float(q_sub[i, j])
                score = float(score_sub[i, j])
                offset = int(offset_sub[i, j])
                tomtom_overlap = int(overlap_sub[i, j])
                strand = "+" if int(strand_sub[i, j]) == 0 else "-"
                reciprocal = bool(ecoli_best[ecoli_index] == bsub_index and bsub_best[bsub_index] == ecoli_index)
            else:
                p_value = 1.0
                q_value = 1.0
                score = np.nan
                offset = np.nan
                tomtom_overlap = 0
                strand = "NA"
                reciprocal = False

            midpoint_difference = abs(ecoli_pattern["median_midpoint"] - bsub_pattern["median_midpoint"])
            alignment_available = bool(alignment["aligned_core_overlap_bp"] >= MIN_ALIGNED_OVERLAP_BP)
            positive_sequence = bool(
                alignment_available and alignment["shift_aligned_core_sequence_cosine"] > 0
            )
            positive_contribution = bool(
                alignment_available and alignment["shift_aligned_core_contribution_pearson"] > 0
            )
            primary_match = bool(
                testable
                and q_value <= 0.05
                and strand == "+"
                and midpoint_difference <= MAX_PAUSE_SHIFT_BP
                and alignment_available
                and positive_sequence
                and positive_contribution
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
                    "ecoli_core_length_bp": core_length(ecoli_pattern),
                    "bsubtilis_core_length_bp": core_length(bsub_pattern),
                    "both_cores_testable": testable,
                    "core_tomtom_p": p_value,
                    "core_tomtom_bh_q": q_value,
                    "core_tomtom_score": score,
                    "core_tomtom_offset": offset,
                    "core_tomtom_overlap": tomtom_overlap,
                    "core_tomtom_strand": strand,
                    "ecoli_median_midpoint": ecoli_pattern["median_midpoint"],
                    "bsubtilis_median_midpoint": bsub_pattern["median_midpoint"],
                    "absolute_midpoint_difference": midpoint_difference,
                    **alignment,
                    "positive_shift_aligned_sequence": positive_sequence,
                    "positive_shift_aligned_contribution": positive_contribution,
                    "robust_primary_cross_species_match": primary_match,
                    "reciprocal_best_core_sequence_match": reciprocal,
                    "robust_reciprocal_conserved_candidate": bool(primary_match and reciprocal),
                }
            )
    frame = pd.DataFrame(rows)
    expected = len(ecoli_patterns) * len(bsub_patterns)
    if len(frame) != expected:
        raise RuntimeError(f"Pair count mismatch for {layer}: {len(frame)} != {expected}")
    return frame


def add_test_confirmation(
    validation_pairs: pd.DataFrame,
    test_pairs: pd.DataFrame,
    ecoli_within: pd.DataFrame,
    bsub_within: pd.DataFrame,
) -> pd.DataFrame:
    candidates = validation_pairs.loc[validation_pairs["robust_reciprocal_conserved_candidate"]]
    ecoli_lookup = ecoli_within.set_index("validation_pattern")
    bsub_lookup = bsub_within.set_index("validation_pattern")
    rows = []
    for record in candidates.to_dict("records"):
        ecoli_member = ecoli_lookup.loc[record["ecoli_pattern"]]
        bsub_member = bsub_lookup.loc[record["bsubtilis_pattern"]]
        ecoli_test = str(ecoli_member["best_test_pattern"])
        bsub_test = str(bsub_member["best_test_pattern"])
        selected = test_pairs.loc[
            (test_pairs["ecoli_pattern"] == ecoli_test)
            & (test_pairs["bsubtilis_pattern"] == bsub_test)
        ]
        if len(selected) != 1:
            raise RuntimeError(f"Mapped test pair missing or duplicated: {ecoli_test}, {bsub_test}")
        test_record = selected.iloc[0]
        both_members_confirmed = bool(
            v1.as_bool(ecoli_member["independently_confirmed"])
            and v1.as_bool(bsub_member["independently_confirmed"])
        )
        strong = bool(
            both_members_confirmed
            and test_record["robust_primary_cross_species_match"]
            and test_record["reciprocal_best_core_sequence_match"]
        )
        rows.append(
            {
                **record,
                "mapped_ecoli_test_pattern": ecoli_test,
                "mapped_bsubtilis_test_pattern": bsub_test,
                "ecoli_validation_member_confirmed_within_species": v1.as_bool(ecoli_member["independently_confirmed"]),
                "bsubtilis_validation_member_confirmed_within_species": v1.as_bool(bsub_member["independently_confirmed"]),
                "both_validation_members_confirmed_within_species": both_members_confirmed,
                "mapped_test_core_tomtom_bh_q": float(test_record["core_tomtom_bh_q"]),
                "mapped_test_core_tomtom_strand": str(test_record["core_tomtom_strand"]),
                "mapped_test_absolute_midpoint_difference": float(test_record["absolute_midpoint_difference"]),
                "mapped_test_best_pause_shift_bp": float(test_record["best_pause_shift_bp"]),
                "mapped_test_aligned_core_overlap_bp": int(test_record["aligned_core_overlap_bp"]),
                "mapped_test_shift_aligned_core_sequence_cosine": float(test_record["shift_aligned_core_sequence_cosine"]),
                "mapped_test_shift_aligned_core_contribution_pearson": float(test_record["shift_aligned_core_contribution_pearson"]),
                "mapped_test_robust_primary_cross_species_match": bool(test_record["robust_primary_cross_species_match"]),
                "mapped_test_reciprocal_best_core_sequence_match": bool(test_record["reciprocal_best_core_sequence_match"]),
                "strong_cross_species_test_replication": strong,
            }
        )
    columns = list(validation_pairs.columns) + [
        "mapped_ecoli_test_pattern",
        "mapped_bsubtilis_test_pattern",
        "ecoli_validation_member_confirmed_within_species",
        "bsubtilis_validation_member_confirmed_within_species",
        "both_validation_members_confirmed_within_species",
        "mapped_test_core_tomtom_bh_q",
        "mapped_test_core_tomtom_strand",
        "mapped_test_absolute_midpoint_difference",
        "mapped_test_best_pause_shift_bp",
        "mapped_test_aligned_core_overlap_bp",
        "mapped_test_shift_aligned_core_sequence_cosine",
        "mapped_test_shift_aligned_core_contribution_pearson",
        "mapped_test_robust_primary_cross_species_match",
        "mapped_test_reciprocal_best_core_sequence_match",
        "strong_cross_species_test_replication",
    ]
    return pd.DataFrame(rows, columns=columns)


def classify(pattern_sets: dict, confirmation: pd.DataFrame) -> pd.DataFrame:
    candidates = set()
    strong = set()
    for row in confirmation.to_dict("records"):
        candidates.update({("ecoli", row["ecoli_pattern"]), ("bsubtilis", row["bsubtilis_pattern"])})
        if row["strong_cross_species_test_replication"]:
            strong.update({("ecoli", row["ecoli_pattern"]), ("bsubtilis", row["bsubtilis_pattern"])})
    rows = []
    for species in ("ecoli", "bsubtilis"):
        for pattern in pattern_sets[(species, "validation")]:
            key = (species, pattern["name"])
            if core_length(pattern) < MIN_CORE_BP:
                status = "core_too_short_for_reliable_cross_species_matching"
            elif key in strong:
                status = "strong_cross_species_test_replicated"
            elif key in candidates:
                status = "validation_robust_candidate_not_strongly_test_replicated"
            else:
                status = "no_robust_reciprocal_cross_species_counterpart_detected"
            rows.append(
                {
                    "species": species,
                    "validation_pattern": pattern["name"],
                    "n_seqlets": pattern["n_seqlets"],
                    "median_midpoint": pattern["median_midpoint"],
                    "core_length_bp": core_length(pattern),
                    "core_consensus": pattern["core_consensus"],
                    "conservation_status": status,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slurm-job-id", required=True)
    args = parser.parse_args()
    final_outdir = v1.OUTROOT / FINAL_NAME
    workdir = v1.OUTROOT / WORK_NAME
    if final_outdir.exists() or final_outdir.is_symlink():
        raise FileExistsError(f"Refusing to overwrite: {final_outdir}")
    if workdir.exists() or workdir.is_symlink():
        raise FileExistsError(f"Refusing to overwrite: {workdir}")
    workdir.mkdir(parents=False)

    observed_hashes = v1.validate_inputs()
    pattern_sets = {
        (species, layer): v1.load_patterns(config[f"{layer}_h5"])
        for species, config in v1.INPUTS.items()
        for layer in ("validation", "test")
    }
    for species, config in v1.INPUTS.items():
        for layer in ("validation", "test"):
            observed = len(pattern_sets[(species, layer)])
            expected = config[f"expected_{layer}_patterns"]
            if observed != expected:
                raise RuntimeError(f"Unexpected {species} {layer} patterns: {observed} != {expected}")

    validation_pairs = compare_pattern_sets(
        pattern_sets[("ecoli", "validation")],
        pattern_sets[("bsubtilis", "validation")],
        "validation_discovery",
    )
    test_pairs = compare_pattern_sets(
        pattern_sets[("ecoli", "test")],
        pattern_sets[("bsubtilis", "test")],
        "independent_test_confirmation",
    )
    v1.atomic_tsv(validation_pairs, workdir / "validation_core_shift_all_99_pairs.tsv")
    v1.atomic_tsv(test_pairs, workdir / "test_core_shift_all_49_pairs.tsv")

    within = {
        species: pd.read_csv(config["within_species_confirmation"], sep="\t")
        for species, config in v1.INPUTS.items()
    }
    confirmation = add_test_confirmation(validation_pairs, test_pairs, within["ecoli"], within["bsubtilis"])
    v1.atomic_tsv(confirmation, workdir / "validation_robust_candidates_with_test_confirmation.tsv")
    classification = classify(pattern_sets, confirmation)
    v1.atomic_tsv(classification, workdir / "validation_pattern_conservation_classification.tsv")

    testable_validation = validation_pairs["both_cores_testable"]
    testable_test = test_pairs["both_cores_testable"]
    finite_testable = bool(
        np.isfinite(
            pd.concat(
                [
                    validation_pairs.loc[testable_validation, ["core_tomtom_p", "core_tomtom_bh_q"]],
                    test_pairs.loc[testable_test, ["core_tomtom_p", "core_tomtom_bh_q"]],
                ]
            ).to_numpy(dtype=float)
        ).all()
    )
    qc = {
        "status": "pass",
        "purpose": "core-trimmed and pause-shift-limited robustness analysis of cross-species TF-MoDISco pattern conservation",
        "slurm_job_id": str(args.slurm_job_id),
        "python": sys.version,
        "platform": platform.platform(),
        "minimum_contribution_core_length_bp": MIN_CORE_BP,
        "minimum_aligned_core_overlap_bp": MIN_ALIGNED_OVERLAP_BP,
        "maximum_allowed_pause_shift_bp": MAX_PAUSE_SHIFT_BP,
        "core_definition": "contiguous bounding interval of positions with absolute contribution at least 30 percent of the pattern maximum, inherited unchanged from v1",
        "core_tomtom_multiple_testing": "Benjamini-Hochberg separately across testable validation and test pairs",
        "robust_primary_rule": "both cores at least 6 bp; core-trimmed Tomtom BH-q <= 0.05; same transcript orientation; median midpoint difference <= 5 bp; at least 6 aligned core bp within shifts -5..+5; positive sequence cosine and positive contribution Pearson at the sequence-optimal allowed shift",
        "robust_conserved_candidate_rule": "robust primary match and reciprocal-best core-trimmed Tomtom match",
        "strong_test_replication_rule": "validation robust reciprocal candidate; both members independently confirmed within species; frozen mapped test pair is robust primary and reciprocal-best",
        "test_not_used_to_change_validation_matching": True,
        "ecoli_validation_patterns": len(pattern_sets[("ecoli", "validation")]),
        "bsubtilis_validation_patterns": len(pattern_sets[("bsubtilis", "validation")]),
        "ecoli_test_patterns": len(pattern_sets[("ecoli", "test")]),
        "bsubtilis_test_patterns": len(pattern_sets[("bsubtilis", "test")]),
        "validation_testable_pairwise_tests": int(testable_validation.sum()),
        "test_testable_pairwise_tests": int(testable_test.sum()),
        "validation_robust_reciprocal_candidates": int(validation_pairs["robust_reciprocal_conserved_candidate"].sum()),
        "test_robust_reciprocal_pairs": int(test_pairs["robust_reciprocal_conserved_candidate"].sum()),
        "strong_cross_species_test_replicated_validation_pairs": int(confirmation["strong_cross_species_test_replication"].sum()) if len(confirmation) else 0,
        "validation_patterns_strongly_replicated": int(classification["conservation_status"].eq("strong_cross_species_test_replicated").sum()),
        "testable_tomtom_values_finite": finite_testable,
        "input_sha256": observed_hashes,
    }
    v1.atomic_json(qc, workdir / "cross_species_pattern_conservation_core_shift_qc.json")
    (workdir / "METHODS_NOTE.md").write_text(
        "# Cross-species TF-MoDISco pattern conservation robustness v2\n\n"
        "Validation patterns define discovery. Contribution-defined cores shorter than 6 bp are classified as insufficient for reliable cross-species matching. Core-trimmed Tomtom provides sequence significance and reciprocal ranking. Pause-relative core alignments are restricted to shifts from -5 to +5 bp, require at least 6 overlapping positions, and require positive sequence cosine and contribution Pearson at the sequence-optimal shift. Independent test patterns are evaluated only after validation matches are frozen.\n"
    )
    output_hashes = {
        path.name: v1.sha256(path)
        for path in sorted(workdir.iterdir())
        if path.is_file()
    }
    v1.atomic_json(
        {"status": "pass", "input_sha256": observed_hashes, "output_sha256_before_manifest_and_marker": output_hashes},
        workdir / "cross_species_pattern_conservation_core_shift_manifest.json",
    )
    (workdir / "CROSS_SPECIES_PATTERN_CONSERVATION_CORE_SHIFT_COMPLETE").write_text("PASS\n")
    os.replace(workdir, final_outdir)
    print("CROSS_SPECIES_PATTERN_CONSERVATION_CORE_SHIFT_DONE")
    print(json.dumps(qc, indent=2, sort_keys=True))
    print(f"output_dir\t{final_outdir}")


if __name__ == "__main__":
    main()
