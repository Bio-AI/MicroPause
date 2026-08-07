#!/usr/bin/env python3
"""Validation-discovery/test-confirmation motif enrichment in DeepSHAP HCRs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import fisher_exact


BASE = Path("/data/szhao_data/03_Bacterial")
BSUB = BASE / "species/bsubtilis"
OUTROOT = BSUB / "results/cross_species_cnn_interpretation"
FINAL_NAME = "hcr_motif_enrichment_validation_test_v1"
WORK_NAME = FINAL_NAME + ".work"
MEME_BIN = Path("/data/szhao_data/software/miniconda3/envs/meme/bin")
STREME = MEME_BIN / "streme"
TOMTOM = MEME_BIN / "tomtom"
TOP_FRACTION = 0.05
MIN_MOTIF_WIDTH = 4
MAX_MOTIF_WIDTH = 12
SCORE_NEGATIVE_QUANTILE = 0.95
N_BLOCK_BOOTSTRAP = 2000
SEED = 42

SPECIES = {
    "ecoli": {
        "label": "Escherichia coli K-12 MG1655",
        "dataset": BASE / "results/model_input/shared_summit_201bp_stratified_all_negative_v1/splits/block50kb_seed42_strict500_frozen/ecoli_posneg201.strict500_frozen.tsv",
        "dataset_sha256": "343cb98d28e41187809de0590b5ce0ce1204cba1315d8a94c7db7ccd44ce31d5",
        "deepshap_dir": BASE / "results/model_cnn/seqonly201_strict500_seed42_v1/deepshap_formal_val_test_v1",
        "expected_hcr": (-10, 4),
        "expected_counts": {"val": {1: 5241, 0: 4955}, "test": {1: 5190, 0: 5275}},
        "databases": {
            "regulondb_confirmed_strong": BASE / "resources/motif_databases/regulondb_v12_pssm_v5_v3/regulondb_v12_pssm_v5_confirmed_strong_tfbs.meme",
            "regulondb_all": BASE / "resources/motif_databases/regulondb_v12_pssm_v5_v3/regulondb_v12_pssm_v5_all_tfbs.meme",
        },
    },
    "bsubtilis": {
        "label": "Bacillus subtilis 168",
        "dataset": BSUB / "results/model_input/shared_summit_201bp_stratified_matched_negative_v1/splits/block50kb_seed42_strict500_frozen/bsubtilis_posneg201.strict500_frozen.tsv",
        "dataset_sha256": "594ef6073c7a74ac9219c420a1064ceace300da9c2ad9df41c49fd3ab87ad0fc",
        "deepshap_dir": BSUB / "results/model_cnn/seqonly201_strict500_seed42_v1/deepshap_formal_val_test_v1",
        "expected_hcr": (-10, 5),
        "expected_counts": {"val": {1: 3226, 0: 3368}, "test": {1: 3381, 0: 3170}},
        "databases": {
            "collectf_exact_genome": BSUB / "resources/motif_databases/known_tf_motifs_20260802_v1/collectf_bsub168_min3.meme",
            "regprecise_bsub168": BSUB / "resources/motif_databases/known_tf_motifs_20260802_v1/regprecise_bsub168_min3.meme",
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


def bh_adjust(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values.copy()
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def validate_regular_file(path: Path) -> None:
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f"Missing, non-file, or symlink input: {path}")


def define_hcr(profile_path: Path, expected_hcr: tuple[int, int]) -> dict:
    profile = pd.read_csv(profile_path, sep="\t")
    required = {"relative_position", "mean_abs_additive_contribution"}
    if not required.issubset(profile.columns) or len(profile) != 201:
        raise RuntimeError(f"Invalid DeepSHAP position profile: {profile_path}")
    if profile["relative_position"].tolist() != list(range(-100, 101)):
        raise RuntimeError(f"Unexpected relative positions: {profile_path}")
    values = profile["mean_abs_additive_contribution"].to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise RuntimeError(f"Invalid absolute contribution values: {profile_path}")
    n_top = int(math.ceil(TOP_FRACTION * len(profile)))
    selected = profile.sort_values(
        ["mean_abs_additive_contribution", "relative_position"],
        ascending=[False, True],
        kind="mergesort",
    ).head(n_top)
    top_positions = sorted(selected["relative_position"].astype(int).tolist())
    hcr = (min(top_positions), max(top_positions))
    if hcr != expected_hcr:
        raise RuntimeError(f"Frozen HCR changed for {profile_path}: {hcr} != {expected_hcr}")
    if not (hcr[0] <= 0 <= hcr[1]) or hcr[1] - hcr[0] + 1 > 25:
        raise RuntimeError(f"HCR failed compact pause-centered gate: {hcr}")
    return {
        "hcr_start_relative_bp": hcr[0],
        "hcr_end_relative_bp": hcr[1],
        "hcr_length_bp": hcr[1] - hcr[0] + 1,
        "top_fraction": TOP_FRACTION,
        "n_top_positions": n_top,
        "top_positions": top_positions,
        "top_position_values": {
            str(int(row.relative_position)): float(row.mean_abs_additive_contribution)
            for row in selected.sort_values("relative_position").itertuples()
        },
    }


def load_dataset(config: dict) -> pd.DataFrame:
    dataset_path = config["dataset"]
    validate_regular_file(dataset_path)
    observed_hash = sha256(dataset_path)
    if observed_hash != config["dataset_sha256"]:
        raise RuntimeError(f"Frozen dataset SHA256 changed: {dataset_path} {observed_hash}")
    frame = pd.read_csv(dataset_path, sep="\t", low_memory=False)
    required = {
        "sequence", "y_binary", "split", "window_id", "genomic_block_id",
        "matched_positive_id", "chrom", "start", "end", "strand",
    }
    if not required.issubset(frame.columns):
        raise RuntimeError(f"Required dataset columns missing: {dataset_path}")
    frame = frame.loc[frame["split"].isin(["val", "test"])].copy()
    frame["y_binary"] = frame["y_binary"].astype(int)
    if not set(frame["y_binary"]) <= {0, 1}:
        raise RuntimeError(f"Non-binary labels: {dataset_path}")
    sequence = frame["sequence"].astype(str).str.upper()
    if not sequence.str.fullmatch("[ACGT]{201}").all():
        raise RuntimeError(f"Invalid or non-201-bp sequences: {dataset_path}")
    frame["sequence"] = sequence
    if frame["window_id"].duplicated().any():
        raise RuntimeError(f"Duplicate window IDs: {dataset_path}")
    for split in ("val", "test"):
        for label in (0, 1):
            observed = int(((frame["split"] == split) & (frame["y_binary"] == label)).sum())
            expected = int(config["expected_counts"][split][label])
            if observed != expected:
                raise RuntimeError(f"Count changed for {dataset_path} {split} label={label}: {observed} != {expected}")
    negatives = frame.loc[frame["y_binary"] == 0]
    matched_fraction = float(negatives["matched_positive_id"].notna().mean())
    if matched_fraction != 1.0:
        raise RuntimeError(f"Not all negatives retain matched-positive provenance: {dataset_path}")
    return frame


def extract_hcr_sequences(frame: pd.DataFrame, hcr: dict) -> pd.DataFrame:
    start = int(hcr["hcr_start_relative_bp"]) + 100
    end_exclusive = int(hcr["hcr_end_relative_bp"]) + 101
    result = frame.copy()
    result["hcr_sequence"] = result["sequence"].str.slice(start, end_exclusive)
    expected_length = int(hcr["hcr_length_bp"])
    if not result["hcr_sequence"].str.fullmatch(f"[ACGT]{{{expected_length}}}").all():
        raise RuntimeError("Invalid extracted HCR sequence")
    return result


def write_fasta(frame: pd.DataFrame, path: Path, species: str, split: str, label: int) -> None:
    subset = frame.loc[(frame["split"] == split) & (frame["y_binary"] == label)]
    with path.open("w") as handle:
        for index, row in subset.iterrows():
            handle.write(f">{species}|{split}|y{label}|row{index}|{row['window_id']}\n{row['hcr_sequence']}\n")


def run_streme(species: str, fasta_paths: dict, species_dir: Path) -> Path:
    streme_dir = species_dir / "streme_validation_discovery"
    stdout_path = species_dir / "streme.stdout.txt"
    stderr_path = species_dir / "streme.stderr.txt"
    command = [
        str(STREME),
        "--p", str(fasta_paths[("val", 1)]),
        "--n", str(fasta_paths[("val", 0)]),
        "--o", str(streme_dir),
        "--dna",
        "--order", "2",
        "--hofract", "0.1",
        "--seed", str(SEED),
        "--evalue",
        "--thresh", "0.05",
        "--minw", str(MIN_MOTIF_WIDTH),
        "--maxw", str(MAX_MOTIF_WIDTH),
        "--align", "center",
        "--verbosity", "2",
        "--desc", f"{species} validation-positive versus matched-negative DeepSHAP HCR",
    ]
    with stdout_path.open("w") as stdout, stderr_path.open("w") as stderr:
        subprocess.run(command, check=True, stdout=stdout, stderr=stderr)
    streme_txt = streme_dir / "streme.txt"
    validate_regular_file(streme_txt)
    return streme_txt


HEADER_NUMBER = re.compile(r"([A-Za-z]+)=\s*([^\s]+)")


def parse_streme_motifs(path: Path) -> list[dict]:
    lines = path.read_text().splitlines()
    motifs = []
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line.startswith("MOTIF "):
            index += 1
            continue
        parts = line.split()
        motif_id = parts[1]
        alt_id = parts[2] if len(parts) > 2 else motif_id
        matrix_index = index + 1
        while matrix_index < len(lines) and "letter-probability matrix:" not in lines[matrix_index]:
            if lines[matrix_index].startswith("MOTIF "):
                raise RuntimeError(f"Missing matrix for motif {motif_id}")
            matrix_index += 1
        if matrix_index >= len(lines):
            raise RuntimeError(f"Missing matrix header for motif {motif_id}")
        attributes = dict(HEADER_NUMBER.findall(lines[matrix_index]))
        if "w" not in attributes:
            raise RuntimeError(f"Motif width missing for {motif_id}: {lines[matrix_index]}")
        width = int(attributes["w"])
        e_value = float(attributes.get("E", "nan"))
        nsites = float(attributes.get("nsites", "nan"))
        matrix_rows = []
        for row_index in range(matrix_index + 1, matrix_index + 1 + width):
            values = [float(value) for value in lines[row_index].split()]
            if len(values) != 4:
                raise RuntimeError(f"Invalid PWM row for {motif_id}: {lines[row_index]}")
            matrix_rows.append(values)
        pwm = np.asarray(matrix_rows, dtype=float)
        if not np.isfinite(pwm).all() or np.any(pwm < 0):
            raise RuntimeError(f"Invalid PWM values for {motif_id}")
        pwm = pwm / pwm.sum(axis=1, keepdims=True)
        consensus = "".join("ACGT"[i] for i in np.argmax(pwm, axis=1))
        motifs.append(
            {
                "motif_id": motif_id,
                "alt_id": alt_id,
                "width": width,
                "streme_e_value": e_value,
                "streme_nsites": nsites,
                "consensus": consensus,
                "pwm": pwm,
            }
        )
        index = matrix_index + 1 + width
    return motifs


BASE_TO_INDEX = {base: index for index, base in enumerate("ACGT")}
COMPLEMENT_INDEX = np.array([3, 2, 1, 0], dtype=int)


def maximum_pwm_scores(sequences: pd.Series, pwm: np.ndarray) -> np.ndarray:
    epsilon = 1e-6
    pwm = pwm + epsilon
    pwm = pwm / pwm.sum(axis=1, keepdims=True)
    forward = np.log2(pwm / 0.25)
    reverse = forward[::-1, :][:, COMPLEMENT_INDEX]
    width = len(pwm)
    scores = np.empty(len(sequences), dtype=float)
    for output_index, sequence in enumerate(sequences.astype(str)):
        encoded = np.fromiter((BASE_TO_INDEX[base] for base in sequence), dtype=int)
        best = -np.inf
        for start in range(len(encoded) - width + 1):
            window = encoded[start : start + width]
            positions = np.arange(width)
            best = max(
                best,
                float(forward[positions, window].sum()),
                float(reverse[positions, window].sum()),
            )
        scores[output_index] = best
    return scores


def corrected_or_ci(a: int, b: int, c: int, d: int) -> tuple[float, float, float]:
    cells = np.asarray([a, b, c, d], dtype=float) + 0.5
    odds_ratio = float((cells[0] * cells[3]) / (cells[1] * cells[2]))
    standard_error = float(np.sqrt(np.sum(1.0 / cells)))
    lower = float(np.exp(np.log(odds_ratio) - 1.96 * standard_error))
    upper = float(np.exp(np.log(odds_ratio) + 1.96 * standard_error))
    return odds_ratio, lower, upper


def block_bootstrap_or(
    subset: pd.DataFrame,
    presence: np.ndarray,
    seed: int,
) -> tuple[float, float, float, float]:
    work = subset[["genomic_block_id", "y_binary"]].copy()
    work["presence"] = np.asarray(presence, dtype=bool)
    blocks = sorted(work["genomic_block_id"].astype(str).unique())
    work["block_key"] = work["genomic_block_id"].astype(str)
    counts = []
    for block in blocks:
        block_frame = work.loc[work["block_key"] == block]
        a = int(((block_frame["y_binary"] == 1) & block_frame["presence"]).sum())
        b = int(((block_frame["y_binary"] == 1) & ~block_frame["presence"]).sum())
        c = int(((block_frame["y_binary"] == 0) & block_frame["presence"]).sum())
        d = int(((block_frame["y_binary"] == 0) & ~block_frame["presence"]).sum())
        counts.append((a, b, c, d))
    block_counts = np.asarray(counts, dtype=float)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(block_counts), size=(N_BLOCK_BOOTSTRAP, len(block_counts)))
    aggregate = block_counts[sampled].sum(axis=1) + 0.5
    bootstrap_or = (aggregate[:, 0] * aggregate[:, 3]) / (aggregate[:, 1] * aggregate[:, 2])
    positive_rate = aggregate[:, 0] / (aggregate[:, 0] + aggregate[:, 1])
    negative_rate = aggregate[:, 2] / (aggregate[:, 2] + aggregate[:, 3])
    rate_difference = positive_rate - negative_rate
    return (
        float(np.quantile(bootstrap_or, 0.025)),
        float(np.quantile(bootstrap_or, 0.975)),
        float(np.quantile(rate_difference, 0.025)),
        float(np.quantile(rate_difference, 0.975)),
    )


def enrichment_statistics(
    subset: pd.DataFrame,
    presence: np.ndarray,
    bootstrap_seed: int,
) -> dict:
    labels = subset["y_binary"].to_numpy(dtype=int)
    presence = np.asarray(presence, dtype=bool)
    a = int(((labels == 1) & presence).sum())
    b = int(((labels == 1) & ~presence).sum())
    c = int(((labels == 0) & presence).sum())
    d = int(((labels == 0) & ~presence).sum())
    _, fisher_p = fisher_exact([[a, b], [c, d]], alternative="greater")
    odds_ratio, ci_low, ci_high = corrected_or_ci(a, b, c, d)
    bootstrap_low, bootstrap_high, rd_low, rd_high = block_bootstrap_or(
        subset, presence, bootstrap_seed
    )
    positive_rate = a / (a + b)
    negative_rate = c / (c + d)
    return {
        "positive_present": a,
        "positive_absent": b,
        "negative_present": c,
        "negative_absent": d,
        "positive_presence_rate": positive_rate,
        "negative_presence_rate": negative_rate,
        "presence_rate_difference": positive_rate - negative_rate,
        "fisher_one_sided_p": float(fisher_p),
        "haldane_odds_ratio": odds_ratio,
        "wald_or_ci95_low": ci_low,
        "wald_or_ci95_high": ci_high,
        "block_bootstrap_or_ci95_low": bootstrap_low,
        "block_bootstrap_or_ci95_high": bootstrap_high,
        "block_bootstrap_rate_difference_ci95_low": rd_low,
        "block_bootstrap_rate_difference_ci95_high": rd_high,
        "n_genomic_blocks": int(subset["genomic_block_id"].nunique()),
    }


def analyze_species_motifs(
    species: str,
    data: pd.DataFrame,
    motifs: list[dict],
) -> pd.DataFrame:
    rows = []
    validation = data.loc[data["split"] == "val"].copy()
    test = data.loc[data["split"] == "test"].copy()
    val_negative = validation.loc[validation["y_binary"] == 0, "hcr_sequence"]
    for motif_index, motif in enumerate(motifs):
        val_scores = maximum_pwm_scores(validation["hcr_sequence"], motif["pwm"])
        test_scores = maximum_pwm_scores(test["hcr_sequence"], motif["pwm"])
        val_negative_scores = maximum_pwm_scores(val_negative, motif["pwm"])
        threshold = float(np.quantile(val_negative_scores, SCORE_NEGATIVE_QUANTILE, method="higher"))
        val_presence = val_scores >= threshold
        test_presence = test_scores >= threshold
        validation_stats = enrichment_statistics(
            validation, val_presence, SEED + motif_index * 10 + 1
        )
        test_stats = enrichment_statistics(
            test, test_presence, SEED + motif_index * 10 + 2
        )
        row = {
            "species": species,
            "motif_id": motif["motif_id"],
            "motif_alt_id": motif["alt_id"],
            "consensus": motif["consensus"],
            "width_bp": motif["width"],
            "streme_e_value": motif["streme_e_value"],
            "streme_nsites": motif["streme_nsites"],
            "validation_negative_score_quantile": SCORE_NEGATIVE_QUANTILE,
            "frozen_score_threshold": threshold,
        }
        row.update({f"validation_{key}": value for key, value in validation_stats.items()})
        row.update({f"test_{key}": value for key, value in test_stats.items()})
        rows.append(row)
    frame = pd.DataFrame(rows)
    if len(frame):
        frame["validation_fisher_bh_q"] = bh_adjust(frame["validation_fisher_one_sided_p"].to_numpy())
        frame["test_fisher_bh_q"] = bh_adjust(frame["test_fisher_one_sided_p"].to_numpy())
        frame["test_confirmed"] = (
            (frame["streme_e_value"] <= 0.05)
            & (frame["test_fisher_bh_q"] <= 0.05)
            & (frame["test_haldane_odds_ratio"] > 1)
            & (frame["test_block_bootstrap_or_ci95_low"] > 1)
            & (frame["test_positive_presence_rate"] > frame["test_negative_presence_rate"])
        )
    else:
        frame = pd.DataFrame(
            columns=[
                "species", "motif_id", "motif_alt_id", "consensus", "width_bp",
                "streme_e_value", "streme_nsites", "validation_negative_score_quantile",
                "frozen_score_threshold", "validation_fisher_bh_q", "test_fisher_bh_q",
                "test_confirmed",
            ]
        )
    return frame


def write_meme_query(species: str, motifs: list[dict], confirmed_ids: set[str], path: Path) -> dict[str, str]:
    selected = [motif for motif in motifs if motif["motif_id"] in confirmed_ids]
    mapping = {}
    with path.open("w") as handle:
        handle.write("MEME version 5\n\nALPHABET= ACGT\n\nstrands: + -\n\n")
        handle.write("Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n")
        for motif in selected:
            query_id = f"{species}__{motif['motif_id']}"
            mapping[query_id] = motif["motif_id"]
            handle.write(f"MOTIF {query_id} {motif['consensus']}\n")
            handle.write(
                f"letter-probability matrix: alength= 4 w= {motif['width']} "
                f"nsites= {max(1, int(round(motif['streme_nsites'])) if np.isfinite(motif['streme_nsites']) else 1)} "
                f"E= {motif['streme_e_value']:.8g}\n"
            )
            for row in motif["pwm"]:
                handle.write(" ".join(f"{value:.8f}" for value in row) + "\n")
            handle.write("\n")
    return mapping


def run_tomtom_annotations(
    species: str,
    config: dict,
    motifs: list[dict],
    result_table: pd.DataFrame,
    species_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    confirmed_ids = set(
        result_table.loc[result_table["test_confirmed"].astype(bool), "motif_id"].astype(str)
    ) if len(result_table) else set()
    query_path = species_dir / "test_confirmed_validation_hcr_motifs.meme"
    query_map = write_meme_query(species, motifs, confirmed_ids, query_path)
    if not confirmed_ids:
        return pd.DataFrame(), pd.DataFrame()
    all_matches = []
    for database_name, database_path in config["databases"].items():
        validate_regular_file(database_path)
        output_dir = species_dir / f"tomtom_{database_name}"
        command = [
            str(TOMTOM), "-oc", str(output_dir), "-dist", "pearson",
            "-min-overlap", str(MIN_MOTIF_WIDTH), "-thresh", "1",
            str(query_path), str(database_path),
        ]
        subprocess.run(command, check=True)
        tomtom_tsv = output_dir / "tomtom.tsv"
        validate_regular_file(tomtom_tsv)
        matches = pd.read_csv(tomtom_tsv, sep="\t", comment="#")
        if len(matches):
            matches.insert(0, "database", database_name)
            matches.insert(0, "species", species)
            matches.insert(
                2,
                "validation_motif_id",
                matches["Query_ID"].map(query_map),
            )
            all_matches.append(matches)
    if not all_matches:
        return pd.DataFrame(), pd.DataFrame()
    combined = pd.concat(all_matches, ignore_index=True)
    q_column = "q-value"
    top_hits = (
        combined.sort_values(
            ["species", "database", "validation_motif_id", q_column, "p-value", "Target_ID"],
            kind="mergesort",
        )
        .groupby(["species", "database", "validation_motif_id"], as_index=False)
        .head(1)
        .reset_index(drop=True)
    )
    return combined, top_hits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slurm-job-id", required=True)
    args = parser.parse_args()
    final_outdir = OUTROOT / FINAL_NAME
    workdir = OUTROOT / WORK_NAME
    if final_outdir.exists() or final_outdir.is_symlink():
        raise FileExistsError(f"Refusing to overwrite: {final_outdir}")
    if workdir.exists() or workdir.is_symlink():
        raise FileExistsError(f"Refusing to overwrite: {workdir}")
    for executable in (STREME, TOMTOM):
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise RuntimeError(f"Required executable unavailable: {executable}")
    workdir.mkdir(parents=False)

    input_hashes = {}
    hcr_rows = []
    count_rows = []
    species_motifs = {}
    species_results = []
    all_tomtom = []
    top_tomtom = []
    for species, config in SPECIES.items():
        species_dir = workdir / species
        species_dir.mkdir()
        profile_path = config["deepshap_dir"] / "deepshap_val_positive_position_summary.tsv"
        qc_path = config["deepshap_dir"] / "deepshap_formal_qc_summary.json"
        marker_path = config["deepshap_dir"] / "FORMAL_DEEPSHAP_COMPLETE"
        for path in (profile_path, qc_path, marker_path, config["dataset"]):
            validate_regular_file(path)
        hcr = define_hcr(profile_path, config["expected_hcr"])
        hcr_rows.append(
            {
                "species": species,
                **{key: value for key, value in hcr.items() if key not in {"top_positions", "top_position_values"}},
                "top_positions_relative_bp": ",".join(map(str, hcr["top_positions"])),
                "selection_source": "validation positives only",
            }
        )
        data = extract_hcr_sequences(load_dataset(config), hcr)
        for split in ("val", "test"):
            for label in (0, 1):
                subset = data.loc[(data["split"] == split) & (data["y_binary"] == label)]
                count_rows.append(
                    {
                        "species": species,
                        "split": split,
                        "label": label,
                        "n_sequences": len(subset),
                        "n_genomic_blocks": int(subset["genomic_block_id"].nunique()),
                        "hcr_length_bp": hcr["hcr_length_bp"],
                    }
                )
        fasta_paths = {}
        for split in ("val", "test"):
            for label in (0, 1):
                path = species_dir / f"{split}_{'positive' if label == 1 else 'negative'}_hcr.fa"
                write_fasta(data, path, species, split, label)
                fasta_paths[(split, label)] = path
        streme_txt = run_streme(species, fasta_paths, species_dir)
        motifs = parse_streme_motifs(streme_txt)
        species_motifs[species] = motifs
        result = analyze_species_motifs(species, data, motifs)
        atomic_tsv(result, species_dir / "motif_validation_test_enrichment.tsv")
        species_results.append(result)
        matches, top_hits = run_tomtom_annotations(
            species, config, motifs, result, species_dir
        )
        if len(matches):
            all_tomtom.append(matches)
        if len(top_hits):
            top_tomtom.append(top_hits)
        input_hashes[species] = {
            "dataset": sha256(config["dataset"]),
            "validation_deepshap_position_summary": sha256(profile_path),
            "deepshap_qc": sha256(qc_path),
            "deepshap_complete_marker": sha256(marker_path),
            "known_motif_databases": {
                name: sha256(path) for name, path in config["databases"].items()
            },
        }

    combined_results = pd.concat(species_results, ignore_index=True)
    atomic_tsv(combined_results, workdir / "motif_validation_test_enrichment_all_species.tsv")
    confirmed = combined_results.loc[combined_results["test_confirmed"].astype(bool)].copy() if len(combined_results) else combined_results.copy()
    atomic_tsv(confirmed, workdir / "test_confirmed_hcr_motifs.tsv")
    atomic_tsv(pd.DataFrame(hcr_rows), workdir / "hcr_definition.tsv")
    atomic_tsv(pd.DataFrame(count_rows), workdir / "sequence_counts.tsv")

    if all_tomtom:
        combined_tomtom = pd.concat(all_tomtom, ignore_index=True)
        top_hits = pd.concat(top_tomtom, ignore_index=True)
        significant = combined_tomtom.loc[combined_tomtom["q-value"] <= 0.05].copy()
    else:
        combined_tomtom = pd.DataFrame()
        top_hits = pd.DataFrame()
        significant = pd.DataFrame()
    atomic_tsv(combined_tomtom, workdir / "known_motif_all_tomtom_matches.tsv")
    atomic_tsv(top_hits, workdir / "known_motif_top_hits.tsv")
    atomic_tsv(significant, workdir / "known_motif_significant_q_le_0.05.tsv")

    qc = {
        "status": "pass",
        "purpose": "PNAS-analogous motif enrichment restricted to validation-defined DeepSHAP high-contribution regions with independent test confirmation",
        "slurm_job_id": str(args.slurm_job_id),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scipy_version": scipy.__version__,
        "streme_version": subprocess.check_output([str(STREME), "--version"], text=True).strip(),
        "tomtom_version": subprocess.check_output([str(TOMTOM), "-version"], text=True).strip(),
        "hcr_rule": "smallest contiguous interval spanning the top ceil(5 percent of 201) validation mean-absolute-additive-DeepSHAP positions; test never used to define HCR",
        "motif_discovery_rule": "STREME differential enrichment, validation positives versus split-matched negatives, DNA, order-2 background, 10 percent internal holdout, seed 42, widths 4-12, E-value <= 0.05",
        "score_threshold_rule": "per motif 95th percentile of validation-negative maximum PWM log-odds scores, frozen before test evaluation, both DNA orientations scanned",
        "test_confirmation_rule": "one-sided Fisher BH-q <= 0.05, odds ratio > 1, positive rate > negative rate, and 2000-replicate 50-kb-block-bootstrap odds-ratio 95 percent CI lower bound > 1",
        "known_motif_annotation_rule": "only independently test-confirmed motifs queried; Tomtom Pearson, minimum overlap 4 bp; q <= 0.05 denotes motif similarity only",
        "test_not_used_for_hcr_or_motif_discovery_or_score_threshold": True,
        "hcr": {row["species"]: [row["hcr_start_relative_bp"], row["hcr_end_relative_bp"]] for row in hcr_rows},
        "validation_discovered_motifs": {
            species: len(motifs) for species, motifs in species_motifs.items()
        },
        "test_confirmed_motifs": {
            species: int((confirmed["species"] == species).sum()) if len(confirmed) else 0
            for species in SPECIES
        },
        "known_database_significant_matches": int(len(significant)),
        "input_sha256": input_hashes,
    }
    atomic_json(qc, workdir / "hcr_motif_enrichment_qc.json")
    (workdir / "METHODS_NOTE.md").write_text(
        "# DeepSHAP HCR motif enrichment\n\n"
        "For each species, the high-contribution region was frozen from validation positives as the smallest contiguous interval spanning the top 5% of the 201-position mean absolute additive DeepSHAP profile. STREME discovered motifs in validation positives relative to matched validation negatives. Each discovered PWM was scanned in validation and independent test HCR sequences using a threshold frozen at the validation-negative 95th percentile. Test enrichment used one-sided Fisher exact tests, BH correction, odds ratios, and 50-kb-block bootstrap confidence intervals. Only test-confirmed motifs were queried against species-specific bacterial TF motif databases; motif similarity does not demonstrate TF binding or pausing causality.\n"
    )
    output_hashes = {
        str(path.relative_to(workdir)): sha256(path)
        for path in sorted(workdir.rglob("*"))
        if path.is_file()
    }
    atomic_json(
        {"status": "pass", "input_sha256": input_hashes, "output_sha256_before_manifest_and_marker": output_hashes},
        workdir / "hcr_motif_enrichment_manifest.json",
    )
    (workdir / "HCR_MOTIF_ENRICHMENT_COMPLETE").write_text("PASS\n")
    os.replace(workdir, final_outdir)
    print("HCR_MOTIF_ENRICHMENT_DONE")
    print(json.dumps(qc, indent=2, sort_keys=True))
    print(f"output_dir\t{final_outdir}")


if __name__ == "__main__":
    main()
