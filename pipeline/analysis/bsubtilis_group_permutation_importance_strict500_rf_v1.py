#!/usr/bin/env python3

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score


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
MATRIX = (
    FEATURE_DIR
    / "bsubtilis_full_feature_rf_v2_dnashape_strict500_frozen_matrix.npz"
)
FEATURES_TSV = FEATURE_DIR / "feature_names.tsv"
ROW_META_TSV = FEATURE_DIR / "row_metadata.tsv"
MODEL_PATH = MODEL_DIR / "random_forest_model.joblib"
RF_METRICS = MODEL_DIR / "metrics.tsv"

EXPECTED_SHA256 = {
    str(MATRIX): "68f12d7f90859ff478dcc61c359a5d5a5840750414c9cf9355a14ec106ce92c3",
    str(MODEL_PATH): "09488ecf59fc9677c5c47bb2d4e2f7a9dbaa8da00b061b5702c5b0527fe0d098",
}
EXPECTED_ROWS = 44150
EXPECTED_FEATURES = 1827
EXPECTED_SPLIT_COUNTS = {"train": 31005, "val": 6594, "test": 6551}
EXPECTED_TEST_ROWS = 6551
EXPECTED_TEST_POSITIVE = 3381
EXPECTED_TEST_NEGATIVE = 3170
EXPECTED_BASELINE_AUROC = 0.8459695906891079
EXPECTED_BASELINE_AUPRC = 0.841845222974251
SEED = 42
N_REPEATS = 10
STRICT_DISTANCE_BP = 500

GROUPS_IN_ORDER = (
    "DNA_shape_DNAshapeR",
    "positional_nucleotide",
    "stacking_energy",
    "RNA_DNA_hybrid_approx",
    "RNA_hairpin_MFE",
    "G4_features_python",
    "GC_composition",
    "kmer3",
    "kmer4",
    "kmer5",
)
EXPECTED_GROUP_COUNTS = {
    "DNA_shape_DNAshapeR": 225,
    "positional_nucleotide": 160,
    "stacking_energy": 21,
    "RNA_DNA_hybrid_approx": 24,
    "RNA_hairpin_MFE": 6,
    "G4_features_python": 32,
    "GC_composition": 15,
    "kmer3": 64,
    "kmer4": 256,
    "kmer5": 1024,
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_tsv(frame, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, sep="\t", index=False)
    os.replace(temporary, path)


def atomic_json(payload, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def summarize(repeats, group):
    subset = repeats.loc[repeats["feature_group"] == group]
    if len(subset) != N_REPEATS:
        raise RuntimeError(f"Unexpected repeat count for {group}")
    return {
        "feature_group": group,
        "n_features": int(subset["n_features"].iloc[0]),
        "n_repeats": len(subset),
        "baseline_auroc": float(subset["baseline_auroc"].iloc[0]),
        "baseline_auprc": float(subset["baseline_auprc"].iloc[0]),
        "permuted_auroc_mean": float(subset["permuted_auroc"].mean()),
        "permuted_auroc_sd": float(subset["permuted_auroc"].std(ddof=1)),
        "auroc_drop_mean": float(subset["auroc_drop"].mean()),
        "auroc_drop_sd": float(subset["auroc_drop"].std(ddof=1)),
        "permuted_auprc_mean": float(subset["permuted_auprc"].mean()),
        "permuted_auprc_sd": float(subset["permuted_auprc"].std(ddof=1)),
        "auprc_drop_mean": float(subset["auprc_drop"].mean()),
        "auprc_drop_sd": float(subset["auprc_drop"].std(ddof=1)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--final-outdir", type=Path, required=True)
    args = parser.parse_args()

    expected_parent = MODEL_DIR
    workdir = args.workdir.resolve()
    final_outdir = args.final_outdir.resolve()
    if workdir.parent != expected_parent or final_outdir.parent != expected_parent:
        raise RuntimeError("Output is outside the approved RF model directory")
    if final_outdir.name != "permutation_importance_group_seed42_v1":
        raise RuntimeError("Unexpected final output directory name")
    if not workdir.name.startswith(final_outdir.name + ".work_"):
        raise RuntimeError("Unexpected work-directory name")
    if workdir.exists() or final_outdir.exists():
        raise FileExistsError("Permutation work or final output already exists")

    for path in (MATRIX, FEATURES_TSV, ROW_META_TSV, MODEL_PATH, RF_METRICS):
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.is_symlink():
            raise RuntimeError(f"Refusing symlink input: {path}")
    observed_hashes = {
        str(path): sha256_file(path) for path in (MATRIX, MODEL_PATH)
    }
    if observed_hashes != EXPECTED_SHA256:
        raise RuntimeError(f"Locked input SHA256 changed: {observed_hashes}")

    workdir.mkdir(parents=True)
    print("BSUB_GROUP_PERMUTATION_IMPORTANCE_START", flush=True)
    print(f"matrix\t{MATRIX}", flush=True)
    print(f"model\t{MODEL_PATH}", flush=True)
    print(f"seed\t{SEED}", flush=True)
    print(f"n_repeats\t{N_REPEATS}", flush=True)

    feature_rows = pd.read_csv(FEATURES_TSV, sep="\t").sort_values(
        "feature_index"
    )
    row_meta = pd.read_csv(ROW_META_TSV, sep="\t")
    with np.load(MATRIX, allow_pickle=True) as matrix:
        required_keys = {"X", "y", "split"}
        missing_keys = required_keys - set(matrix.files)
        if missing_keys:
            raise RuntimeError(f"Missing matrix keys: {sorted(missing_keys)}")
        x = matrix["X"]
        y = matrix["y"].astype(np.int8)
        split = matrix["split"].astype(str)

    if x.shape != (EXPECTED_ROWS, EXPECTED_FEATURES):
        raise RuntimeError(f"Unexpected matrix shape: {x.shape}")
    if len(y) != EXPECTED_ROWS or len(split) != EXPECTED_ROWS:
        raise RuntimeError("Matrix row arrays are misaligned")
    if len(row_meta) != EXPECTED_ROWS:
        raise RuntimeError("Row metadata count changed")
    if len(feature_rows) != EXPECTED_FEATURES:
        raise RuntimeError("Feature metadata count changed")
    expected_indices = np.arange(EXPECTED_FEATURES)
    if not np.array_equal(
        feature_rows["feature_index"].astype(int).to_numpy(), expected_indices
    ):
        raise RuntimeError("Feature indices are not exactly 0..1826")
    if row_meta["window_id"].astype(str).duplicated().any():
        raise RuntimeError("Row metadata window IDs are not unique")

    split_counts = pd.Series(split).value_counts().to_dict()
    if split_counts != EXPECTED_SPLIT_COUNTS:
        raise RuntimeError(f"Split counts changed: {split_counts}")
    test_idx = np.flatnonzero(split == "test")
    if len(test_idx) != EXPECTED_TEST_ROWS:
        raise RuntimeError("Test row count changed")
    x_test = np.ascontiguousarray(x[test_idx])
    y_test = y[test_idx]
    if int(y_test.sum()) != EXPECTED_TEST_POSITIVE:
        raise RuntimeError("Test positive count changed")
    if int((y_test == 0).sum()) != EXPECTED_TEST_NEGATIVE:
        raise RuntimeError("Test negative count changed")

    group_counts = feature_rows["feature_group"].value_counts().to_dict()
    if group_counts != EXPECTED_GROUP_COUNTS:
        raise RuntimeError(f"Feature-group counts changed: {group_counts}")
    groups_to_indices = {
        group: feature_rows.loc[
            feature_rows["feature_group"] == group, "feature_index"
        ].astype(int).to_numpy()
        for group in GROUPS_IN_ORDER
    }

    model = joblib.load(MODEL_PATH)
    if int(model.n_features_in_) != EXPECTED_FEATURES:
        raise RuntimeError("RF model feature count changed")
    baseline_score = model.predict_proba(x_test)[:, 1]
    baseline_auroc = float(roc_auc_score(y_test, baseline_score))
    baseline_auprc = float(average_precision_score(y_test, baseline_score))
    if not np.isclose(
        baseline_auroc, EXPECTED_BASELINE_AUROC, rtol=0, atol=1e-12
    ):
        raise RuntimeError(f"RF baseline AUROC changed: {baseline_auroc}")
    if not np.isclose(
        baseline_auprc, EXPECTED_BASELINE_AUPRC, rtol=0, atol=1e-12
    ):
        raise RuntimeError(f"RF baseline AUPRC changed: {baseline_auprc}")
    print(f"test_rows\t{len(test_idx)}", flush=True)
    print(f"baseline_auroc\t{baseline_auroc:.8f}", flush=True)
    print(f"baseline_auprc\t{baseline_auprc:.8f}", flush=True)

    repeat_rows = []
    for group_i, group in enumerate(GROUPS_IN_ORDER):
        columns = groups_to_indices[group]
        for repeat in range(N_REPEATS):
            permutation_seed = SEED + group_i * 1000 + repeat
            rng = np.random.default_rng(permutation_seed)
            permutation = rng.permutation(len(x_test))
            x_permuted = x_test.copy()
            x_permuted[:, columns] = x_test[permutation][:, columns]
            score = model.predict_proba(x_permuted)[:, 1]
            permuted_auroc = float(roc_auc_score(y_test, score))
            permuted_auprc = float(average_precision_score(y_test, score))
            row = {
                "feature_group": group,
                "repeat": repeat,
                "permutation_seed": permutation_seed,
                "n_features": len(columns),
                "n_test": len(test_idx),
                "baseline_auroc": baseline_auroc,
                "baseline_auprc": baseline_auprc,
                "permuted_auroc": permuted_auroc,
                "permuted_auprc": permuted_auprc,
                "auroc_drop": baseline_auroc - permuted_auroc,
                "auprc_drop": baseline_auprc - permuted_auprc,
            }
            repeat_rows.append(row)
            print(
                f"PERM\t{group}\trepeat={repeat}"
                f"\tn_features={len(columns)}"
                f"\tAUROC_DROP={row['auroc_drop']:.6f}"
                f"\tAUPRC_DROP={row['auprc_drop']:.6f}",
                flush=True,
            )

    repeats = pd.DataFrame(repeat_rows)
    if len(repeats) != len(GROUPS_IN_ORDER) * N_REPEATS:
        raise RuntimeError("Unexpected total permutation row count")
    summary = pd.DataFrame(
        [summarize(repeats, group) for group in GROUPS_IN_ORDER]
    ).sort_values("auroc_drop_mean", ascending=False)
    if not np.isfinite(
        repeats.select_dtypes(include=[np.number]).to_numpy()
    ).all():
        raise RuntimeError("Non-finite permutation output")
    if not np.isfinite(
        summary.select_dtypes(include=[np.number]).to_numpy()
    ).all():
        raise RuntimeError("Non-finite permutation summary")

    repeats_path = workdir / "group_permutation_importance_repeats.tsv"
    summary_path = workdir / "group_permutation_importance_summary.tsv"
    atomic_tsv(repeats, repeats_path)
    atomic_tsv(summary, summary_path)
    metadata = {
        "status": "PASS",
        "species": "Bacillus subtilis 168",
        "analysis": "RF test-set group permutation importance",
        "seed": SEED,
        "n_repeats": N_REPEATS,
        "strict_distance_bp": STRICT_DISTANCE_BP,
        "matrix": str(MATRIX),
        "model": str(MODEL_PATH),
        "feature_names": str(FEATURES_TSV),
        "row_metadata": str(ROW_META_TSV),
        "input_sha256": observed_hashes,
        "output_dir": str(final_outdir),
        "test_rows": len(test_idx),
        "test_positive": EXPECTED_TEST_POSITIVE,
        "test_negative": EXPECTED_TEST_NEGATIVE,
        "baseline_auroc": baseline_auroc,
        "baseline_auprc": baseline_auprc,
        "groups_in_permutation_order": list(GROUPS_IN_ORDER),
        "feature_group_counts": EXPECTED_GROUP_COUNTS,
        "permutation_unit": (
            "one common row permutation is applied to all columns in a feature "
            "group, preserving within-group correlation"
        ),
        "sd_definition": "sample standard deviation across 10 repeats, ddof=1",
        "test_used_for_model_training_or_selection": False,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sklearn_version": sklearn.__version__,
    }
    atomic_json(metadata, workdir / "run_metadata.json")
    (workdir / "PERMUTATION_COMPLETE").write_text("complete\n")

    if final_outdir.exists():
        raise FileExistsError(final_outdir)
    os.replace(workdir, final_outdir)
    print("BSUB_GROUP_PERMUTATION_IMPORTANCE_DONE", flush=True)
    print(f"output_dir\t{final_outdir}", flush=True)
    for row in summary.itertuples(index=False):
        print(
            f"SUMMARY\t{row.feature_group}"
            f"\tAUROC_DROP={row.auroc_drop_mean:.6f}+/-{row.auroc_drop_sd:.6f}"
            f"\tAUPRC_DROP={row.auprc_drop_mean:.6f}+/-{row.auprc_drop_sd:.6f}",
            flush=True,
        )

if __name__ == "__main__":
    main()
