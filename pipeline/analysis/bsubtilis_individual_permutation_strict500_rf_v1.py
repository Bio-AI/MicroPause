#!/usr/bin/env python3
from __future__ import annotations

import argparse
import bisect
import csv
import json
import os
import platform
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


SCREEN_SEED_BASE = 42
SCREEN_REPEATS = 3
TEST_SEED_BASE = 1_000_042
TEST_REPEATS = 10
STRICT_DISTANCE_BP = 500
TOP_CANDIDATES = 20
TOP_REPORT = 10

BASE = Path("/data/szhao_data/03_Bacterial/species/bsubtilis")
FEATURE_DIR = (
    BASE
    / "results/model_input/shared_summit_201bp_stratified_matched_negative_v1"
    / "features/full_feature_rf_v2_dnashape_strict500_frozen_v1"
)
MODEL_DIR = (
    BASE
    / "results/model_rf/full_feature_rf_v2_dnashape_strict500_seed42_v1"
)
MATRIX = FEATURE_DIR / "bsubtilis_full_feature_rf_v2_dnashape_strict500_frozen_matrix.npz"
FEATURES_TSV = FEATURE_DIR / "feature_names.tsv"
ROW_META_TSV = FEATURE_DIR / "row_metadata.tsv"
MODEL_PATH = MODEL_DIR / "random_forest_model.joblib"
OUTDIR = MODEL_DIR / "individual_permutation_valscreen_testconfirm_v1"
SCREEN_DIR = OUTDIR / "validation_screen_chunks"

EXPECTED_ROWS = 44_150
EXPECTED_FEATURES = 1_827
EXPECTED_SPLIT_COUNTS = {"train": 31_005, "val": 6_594, "test": 6_551}
EXPECTED_VAL_POSITIVE = 3_226
EXPECTED_TEST_POSITIVE = 3_381


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Two-stage individual-feature permutation importance for the fixed "
            "strict500 Random Forest."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    screen = subparsers.add_parser("screen")
    screen.add_argument("--chunk-id", type=int, required=True)
    screen.add_argument("--n-chunks", type=int, required=True)

    confirm = subparsers.add_parser("confirm")
    confirm.add_argument("--n-chunks", type=int, required=True)
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv_atomic(
    path: Path,
    rows: list[dict],
    fieldnames: list[str],
) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            delimiter="\t",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def write_json_atomic(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temp, path)


def build_strict_keep_mask(
    row_meta: list[dict[str, str]],
    split: np.ndarray,
) -> np.ndarray:
    by_ch_split: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for index, row in enumerate(row_meta):
        by_ch_split[(row["chrom"], split[index])].append(
            (int(row["center_1based"]), index)
        )

    centers_by_ch_split: dict[tuple[str, str], list[int]] = {}
    for key, items in by_ch_split.items():
        items.sort()
        centers_by_ch_split[key] = [center for center, _ in items]

    keep = np.ones(len(row_meta), dtype=bool)
    split_names = sorted(set(split))
    for index, row in enumerate(row_meta):
        center = int(row["center_1based"])
        for other_split in split_names:
            if other_split == split[index]:
                continue
            centers = centers_by_ch_split.get((row["chrom"], other_split), [])
            left = bisect.bisect_left(centers, center - STRICT_DISTANCE_BP)
            if left < len(centers) and centers[left] <= center + STRICT_DISTANCE_BP:
                keep[index] = False
                break
    return keep


def load_inputs() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[dict[str, str]],
    list[dict[str, str]],
]:
    row_meta = read_tsv(ROW_META_TSV)
    feature_rows = read_tsv(FEATURES_TSV)
    feature_rows.sort(key=lambda row: int(row["feature_index"]))

    with np.load(MATRIX, allow_pickle=True) as matrix:
        x = matrix["X"]
        y = matrix["y"].astype(np.int8)
        split = matrix["split"].astype(str)

    if len(row_meta) != x.shape[0] or len(y) != x.shape[0] or len(split) != x.shape[0]:
        raise RuntimeError("Row metadata, labels, split, and matrix row counts differ.")
    if len(feature_rows) != x.shape[1]:
        raise RuntimeError("Feature metadata and matrix column counts differ.")
    expected_indices = list(range(x.shape[1]))
    observed_indices = [int(row["feature_index"]) for row in feature_rows]
    if observed_indices != expected_indices:
        raise RuntimeError("Feature indices are not exactly 0..n_features-1.")
    if len({row["feature_name"] for row in feature_rows}) != len(feature_rows):
        raise RuntimeError("Feature names are not unique.")
    if x.shape != (EXPECTED_ROWS, EXPECTED_FEATURES):
        raise RuntimeError(f"Unexpected matrix shape: {x.shape}.")
    observed_split_counts = {
        name: int((split == name).sum()) for name in ("train", "val", "test")
    }
    if observed_split_counts != EXPECTED_SPLIT_COUNTS:
        raise RuntimeError(f"Unexpected split counts: {observed_split_counts}.")
    if int(y[split == "val"].sum()) != EXPECTED_VAL_POSITIVE:
        raise RuntimeError("Validation positive count changed.")
    if int(y[split == "test"].sum()) != EXPECTED_TEST_POSITIVE:
        raise RuntimeError("Test positive count changed.")
    return x, y, split, row_meta, feature_rows


def load_model(n_features: int):
    model = joblib.load(MODEL_PATH)
    if int(model.n_features_in_) != n_features:
        raise RuntimeError(
            f"Model expects {model.n_features_in_} features, matrix has {n_features}."
        )
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    model.set_params(n_jobs=max(1, cpus))
    return model


def evaluate_baseline(model, x_eval: np.ndarray, y_eval: np.ndarray) -> tuple[float, float]:
    score = model.predict_proba(x_eval)[:, 1]
    return (
        float(roc_auc_score(y_eval, score)),
        float(average_precision_score(y_eval, score)),
    )


def expected_chunk_indices(
    n_features: int,
    n_chunks: int,
    chunk_id: int,
) -> np.ndarray:
    if n_chunks < 1 or not 0 <= chunk_id < n_chunks:
        raise ValueError("Invalid chunk definition.")
    return np.array_split(np.arange(n_features, dtype=int), n_chunks)[chunk_id]


def screen_chunk(chunk_id: int, n_chunks: int) -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    SCREEN_DIR.mkdir(parents=True, exist_ok=True)

    x, y, split, row_meta, feature_rows = load_inputs()
    feature_indices = expected_chunk_indices(x.shape[1], n_chunks, chunk_id)
    output_path = SCREEN_DIR / f"chunk_{chunk_id:02d}.tsv"
    metadata_path = SCREEN_DIR / f"chunk_{chunk_id:02d}.json"

    if output_path.exists():
        existing = pd.read_csv(output_path, sep="\t")
        expected_rows = len(feature_indices) * SCREEN_REPEATS
        if (
            len(existing) == expected_rows
            and set(existing["feature_index"].astype(int)) == set(feature_indices.tolist())
            and existing.groupby("feature_index")["repeat"].nunique().eq(SCREEN_REPEATS).all()
        ):
            print(f"CHUNK_ALREADY_COMPLETE\t{output_path}", flush=True)
            return
        raise RuntimeError(f"Existing chunk is incomplete or inconsistent: {output_path}")

    keep = build_strict_keep_mask(row_meta, split)
    if not keep.all():
        raise RuntimeError(
            "The frozen B. subtilis strict500 matrix contains cross-split "
            "neighbors within 500 bp."
        )
    val_indices = np.where(keep & (split == "val"))[0]
    x_val = x[val_indices].copy()
    y_val = y[val_indices]
    del x

    model = load_model(x_val.shape[1])
    baseline_auroc, baseline_auprc = evaluate_baseline(model, x_val, y_val)
    print(
        f"SCREEN_START\tchunk={chunk_id}/{n_chunks}\tfeatures={len(feature_indices)}"
        f"\tval_n={len(y_val)}\tbaseline_auroc={baseline_auroc:.8f}"
        f"\tbaseline_auprc={baseline_auprc:.8f}",
        flush=True,
    )

    rows: list[dict] = []
    for local_rank, feature_index in enumerate(feature_indices, start=1):
        feature = feature_rows[int(feature_index)]
        original = x_val[:, feature_index].copy()
        try:
            for repeat in range(SCREEN_REPEATS):
                seed = SCREEN_SEED_BASE + int(feature_index) * 1000 + repeat
                rng = np.random.default_rng(seed)
                permutation = rng.permutation(x_val.shape[0])
                x_val[:, feature_index] = original[permutation]
                score = model.predict_proba(x_val)[:, 1]
                permuted_auroc = float(roc_auc_score(y_val, score))
                permuted_auprc = float(average_precision_score(y_val, score))
                rows.append(
                    {
                        "feature_index": int(feature_index),
                        "feature_name": feature["feature_name"],
                        "feature_group": feature["feature_group"],
                        "repeat": repeat,
                        "seed": seed,
                        "n_validation": int(len(y_val)),
                        "baseline_auroc": baseline_auroc,
                        "baseline_auprc": baseline_auprc,
                        "permuted_auroc": permuted_auroc,
                        "permuted_auprc": permuted_auprc,
                        "auroc_drop": baseline_auroc - permuted_auroc,
                        "auprc_drop": baseline_auprc - permuted_auprc,
                    }
                )
        finally:
            x_val[:, feature_index] = original

        if local_rank % 10 == 0 or local_rank == len(feature_indices):
            print(
                f"SCREEN_PROGRESS\tchunk={chunk_id}\t"
                f"{local_rank}/{len(feature_indices)}",
                flush=True,
            )

    header = [
        "feature_index",
        "feature_name",
        "feature_group",
        "repeat",
        "seed",
        "n_validation",
        "baseline_auroc",
        "baseline_auprc",
        "permuted_auroc",
        "permuted_auprc",
        "auroc_drop",
        "auprc_drop",
    ]
    write_tsv_atomic(output_path, rows, header)
    write_json_atomic(
        metadata_path,
        {
            "status": "complete",
            "command": "screen",
            "chunk_id": chunk_id,
            "n_chunks": n_chunks,
            "feature_start": int(feature_indices[0]),
            "feature_end": int(feature_indices[-1]),
            "n_features": int(len(feature_indices)),
            "screen_repeats": SCREEN_REPEATS,
            "screen_seed_base": SCREEN_SEED_BASE,
            "n_validation": int(len(y_val)),
            "baseline_auroc": baseline_auroc,
            "baseline_auprc": baseline_auprc,
            "model": str(MODEL_PATH),
            "matrix": str(MATRIX),
            "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        },
    )
    print(f"SCREEN_DONE\t{output_path}", flush=True)


def summarize_repeats(
    repeats: pd.DataFrame,
    prefix: str,
) -> pd.DataFrame:
    summary_rows: list[dict] = []
    keys = ["feature_index", "feature_name", "feature_group"]
    for key, subset in repeats.groupby(keys, sort=False):
        auroc_drops = subset["auroc_drop"].to_numpy(dtype=float)
        auprc_drops = subset["auprc_drop"].to_numpy(dtype=float)
        permuted_auroc = subset["permuted_auroc"].to_numpy(dtype=float)
        permuted_auprc = subset["permuted_auprc"].to_numpy(dtype=float)
        summary_rows.append(
            {
                "feature_index": int(key[0]),
                "feature_name": key[1],
                "feature_group": key[2],
                "n_repeats": int(len(subset)),
                "baseline_auroc": float(subset["baseline_auroc"].iloc[0]),
                "baseline_auprc": float(subset["baseline_auprc"].iloc[0]),
                "permuted_auroc_mean": float(permuted_auroc.mean()),
                "permuted_auroc_sd": float(permuted_auroc.std(ddof=1)),
                "auroc_drop_mean": float(auroc_drops.mean()),
                "auroc_drop_sd": float(auroc_drops.std(ddof=1)),
                "permuted_auprc_mean": float(permuted_auprc.mean()),
                "permuted_auprc_sd": float(permuted_auprc.std(ddof=1)),
                "auprc_drop_mean": float(auprc_drops.mean()),
                "auprc_drop_sd": float(auprc_drops.std(ddof=1)),
                "evaluation_set": prefix,
            }
        )
    return pd.DataFrame(summary_rows)


def validate_screen_chunks(
    n_chunks: int,
    feature_rows: list[dict[str, str]],
) -> pd.DataFrame:
    expected_paths = [SCREEN_DIR / f"chunk_{chunk_id:02d}.tsv" for chunk_id in range(n_chunks)]
    missing = [str(path) for path in expected_paths if not path.exists()]
    if missing:
        raise RuntimeError(f"Missing validation screen chunks: {missing}")

    repeats = pd.concat(
        [pd.read_csv(path, sep="\t") for path in expected_paths],
        ignore_index=True,
    )
    expected_features = set(range(len(feature_rows)))
    observed_features = set(repeats["feature_index"].astype(int))
    if observed_features != expected_features:
        raise RuntimeError("Validation chunks do not cover exactly all feature indices.")
    if repeats.duplicated(["feature_index", "repeat"]).any():
        raise RuntimeError("Duplicate feature/repeat rows in validation chunks.")
    repeat_counts = repeats.groupby("feature_index")["repeat"].nunique()
    if not repeat_counts.eq(SCREEN_REPEATS).all():
        raise RuntimeError("Not every validation feature has exactly three repeats.")
    expected_rows = len(feature_rows) * SCREEN_REPEATS
    if len(repeats) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} validation rows, observed {len(repeats)}."
        )

    names = {int(row["feature_index"]): row["feature_name"] for row in feature_rows}
    groups = {int(row["feature_index"]): row["feature_group"] for row in feature_rows}
    if not repeats.apply(
        lambda row: row["feature_name"] == names[int(row["feature_index"])],
        axis=1,
    ).all():
        raise RuntimeError("Feature-name mismatch between chunks and feature metadata.")
    if not repeats.apply(
        lambda row: row["feature_group"] == groups[int(row["feature_index"])],
        axis=1,
    ).all():
        raise RuntimeError("Feature-group mismatch between chunks and feature metadata.")
    return repeats.sort_values(["feature_index", "repeat"]).reset_index(drop=True)


def confirm_top_candidates(n_chunks: int) -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    completion_marker = OUTDIR / "completion.ok"
    if completion_marker.exists():
        print(f"CONFIRM_ALREADY_COMPLETE\t{completion_marker}", flush=True)
        return

    final_paths = [
        OUTDIR / "validation_individual_permutation_repeats.tsv",
        OUTDIR / "validation_individual_permutation_summary.tsv",
        OUTDIR / "validation_top20_candidates.tsv",
        OUTDIR / "test_top20_individual_permutation_repeats.tsv",
        OUTDIR / "test_top20_individual_permutation_summary.tsv",
        OUTDIR / "test_top10_individual_features.tsv",
        OUTDIR / "run_metadata.json",
    ]
    unexpected = [str(path) for path in final_paths if path.exists()]
    if unexpected:
        raise RuntimeError(
            "Final outputs exist without completion marker; inspect before rerun: "
            + ", ".join(unexpected)
        )

    x, y, split, row_meta, feature_rows = load_inputs()
    validation_repeats = validate_screen_chunks(n_chunks, feature_rows)
    validation_summary = summarize_repeats(validation_repeats, "validation")
    validation_summary = validation_summary.sort_values(
        ["auroc_drop_mean", "feature_index"],
        ascending=[False, True],
    ).reset_index(drop=True)
    validation_summary.insert(
        0,
        "validation_rank",
        np.arange(1, len(validation_summary) + 1),
    )
    top20 = validation_summary.head(TOP_CANDIDATES).copy()

    keep = build_strict_keep_mask(row_meta, split)
    if not keep.all():
        raise RuntimeError(
            "The frozen B. subtilis strict500 matrix contains cross-split "
            "neighbors within 500 bp."
        )
    test_indices = np.where(keep & (split == "test"))[0]
    x_test = x[test_indices].copy()
    y_test = y[test_indices]
    del x

    model = load_model(x_test.shape[1])
    baseline_auroc, baseline_auprc = evaluate_baseline(model, x_test, y_test)
    print(
        f"CONFIRM_START\tcandidates={TOP_CANDIDATES}\ttest_n={len(y_test)}"
        f"\tbaseline_auroc={baseline_auroc:.8f}"
        f"\tbaseline_auprc={baseline_auprc:.8f}",
        flush=True,
    )

    test_rows: list[dict] = []
    for candidate_number, candidate in enumerate(
        top20.itertuples(index=False),
        start=1,
    ):
        feature_index = int(candidate.feature_index)
        original = x_test[:, feature_index].copy()
        try:
            for repeat in range(TEST_REPEATS):
                seed = TEST_SEED_BASE + feature_index * 1000 + repeat
                rng = np.random.default_rng(seed)
                permutation = rng.permutation(x_test.shape[0])
                x_test[:, feature_index] = original[permutation]
                score = model.predict_proba(x_test)[:, 1]
                permuted_auroc = float(roc_auc_score(y_test, score))
                permuted_auprc = float(average_precision_score(y_test, score))
                test_rows.append(
                    {
                        "validation_rank": int(candidate.validation_rank),
                        "validation_auroc_drop_mean": float(candidate.auroc_drop_mean),
                        "feature_index": feature_index,
                        "feature_name": candidate.feature_name,
                        "feature_group": candidate.feature_group,
                        "repeat": repeat,
                        "seed": seed,
                        "n_test": int(len(y_test)),
                        "baseline_auroc": baseline_auroc,
                        "baseline_auprc": baseline_auprc,
                        "permuted_auroc": permuted_auroc,
                        "permuted_auprc": permuted_auprc,
                        "auroc_drop": baseline_auroc - permuted_auroc,
                        "auprc_drop": baseline_auprc - permuted_auprc,
                    }
                )
        finally:
            x_test[:, feature_index] = original
        print(
            f"CONFIRM_PROGRESS\t{candidate_number}/{TOP_CANDIDATES}"
            f"\tfeature={candidate.feature_name}",
            flush=True,
        )

    test_repeats = pd.DataFrame(test_rows)
    test_summary = summarize_repeats(test_repeats, "test")
    validation_lookup = top20.set_index("feature_index")[
        ["validation_rank", "auroc_drop_mean", "auroc_drop_sd"]
    ].rename(
        columns={
            "auroc_drop_mean": "validation_auroc_drop_mean",
            "auroc_drop_sd": "validation_auroc_drop_sd",
        }
    )
    test_summary = test_summary.merge(
        validation_lookup,
        left_on="feature_index",
        right_index=True,
        how="left",
        validate="one_to_one",
    )
    test_summary = test_summary.sort_values(
        ["auroc_drop_mean", "feature_index"],
        ascending=[False, True],
    ).reset_index(drop=True)
    test_summary.insert(0, "test_rank", np.arange(1, len(test_summary) + 1))
    top10 = test_summary.head(TOP_REPORT).copy()

    validation_repeat_header = validation_repeats.columns.tolist()
    validation_summary_header = validation_summary.columns.tolist()
    top20_header = top20.columns.tolist()
    test_repeat_header = test_repeats.columns.tolist()
    test_summary_header = test_summary.columns.tolist()
    top10_header = top10.columns.tolist()

    outputs = [
        (
            final_paths[0],
            validation_repeats.to_dict("records"),
            validation_repeat_header,
        ),
        (
            final_paths[1],
            validation_summary.to_dict("records"),
            validation_summary_header,
        ),
        (final_paths[2], top20.to_dict("records"), top20_header),
        (final_paths[3], test_repeats.to_dict("records"), test_repeat_header),
        (final_paths[4], test_summary.to_dict("records"), test_summary_header),
        (final_paths[5], top10.to_dict("records"), top10_header),
    ]
    for path, rows, header in outputs:
        write_tsv_atomic(path, rows, header)

    metadata = {
        "status": "complete",
        "workflow": (
            "screen all individual features on validation, select top 20 by "
            "mean AUROC loss, confirm candidates on fixed test, report test top 10"
        ),
        "selection_set": "validation",
        "confirmation_set": "test",
        "screen_seed_base": SCREEN_SEED_BASE,
        "screen_repeats": SCREEN_REPEATS,
        "test_seed_base": TEST_SEED_BASE,
        "test_repeats": TEST_REPEATS,
        "strict_distance_bp": STRICT_DISTANCE_BP,
        "n_chunks": n_chunks,
        "n_features_screened": int(len(feature_rows)),
        "top_candidates": TOP_CANDIDATES,
        "top_reported": TOP_REPORT,
        "n_validation": int(validation_repeats["n_validation"].iloc[0]),
        "n_test": int(len(y_test)),
        "test_baseline_auroc": baseline_auroc,
        "test_baseline_auprc": baseline_auprc,
        "model": str(MODEL_PATH),
        "matrix": str(MATRIX),
        "feature_names": str(FEATURES_TSV),
        "row_metadata": str(ROW_META_TSV),
        "output_dir": str(OUTDIR),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sklearn_version": __import__("sklearn").__version__,
    }
    write_json_atomic(final_paths[6], metadata)
    completion_marker.write_text(
        "complete\n",
        encoding="utf-8",
    )
    print(f"CONFIRM_DONE\t{OUTDIR}", flush=True)


def main() -> None:
    args = parse_args()
    if args.command == "screen":
        screen_chunk(args.chunk_id, args.n_chunks)
    elif args.command == "confirm":
        confirm_top_candidates(args.n_chunks)
    else:
        raise RuntimeError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
