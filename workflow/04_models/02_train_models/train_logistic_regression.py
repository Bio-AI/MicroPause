#!/usr/bin/env python3
"""Train a train-scaled, validation-selected L2 logistic-regression model."""

import argparse
import platform
import warnings
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from model_data import SPECIES, load_feature_matrix, metrics, prediction_rows, prepare_output, sha256_file, write_json, write_tsv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=sorted(SPECIES), required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--feature-qc", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    outdir = prepare_output(args.outdir)
    x, y, _, names, metadata, indices, feature_qc = load_feature_matrix(args.species, args.matrix, args.metadata, args.feature_qc)
    scaler = StandardScaler(copy=True)
    scaled = {"train": scaler.fit_transform(x[indices["train"]]), "val": scaler.transform(x[indices["val"]]), "test": scaler.transform(x[indices["test"]])}
    if not all(np.isfinite(value).all() for value in scaled.values()):
        raise RuntimeError("Non-finite scaled feature value")
    candidates, grid = {}, []
    for value in (0.001, 0.01, 0.1, 1.0, 10.0):
        model = LogisticRegression(penalty="l2", C=value, solver="lbfgs", max_iter=2000, tol=1e-4, fit_intercept=True, class_weight=None, random_state=42)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(scaled["train"], y[indices["train"]])
        score = model.predict_proba(scaled["val"])[:, 1]
        row = {"C": value, "val_auroc": float(roc_auc_score(y[indices["val"]], score)), "val_auprc": float(average_precision_score(y[indices["val"]], score)), "n_iter": int(model.n_iter_[0]), "converged": not any(issubclass(item.category, ConvergenceWarning) for item in caught)}
        candidates[value] = model
        grid.append(row)
    selected = max(grid, key=lambda row: (row["val_auroc"], row["val_auprc"], -row["C"]))
    model = candidates[selected["C"]]
    scores = {name: model.predict_proba(scaled[name])[:, 1] for name in ("train", "val", "test")}
    metric_rows = [metrics(name, y[indices[name]], scores[name]) for name in ("train", "val", "test")]
    write_tsv(outdir / "validation_grid.tsv", grid, list(grid[0]))
    write_tsv(outdir / "metrics.tsv", metric_rows, list(metric_rows[0]))
    predictions = prediction_rows(metadata, indices, scores, "lr_score")
    write_tsv(outdir / "predictions_all_splits.tsv", predictions, list(predictions[0]))
    coefficient_rows = [{"feature_index": i, "feature_name": name, "standardized_coefficient": float(value)} for i, (name, value) in enumerate(zip(names, model.coef_[0]))]
    write_tsv(outdir / "standardized_coefficients.tsv", coefficient_rows, list(coefficient_rows[0]))
    joblib.dump(scaler, outdir / "standard_scaler.joblib")
    joblib.dump(model, outdir / "logistic_regression.joblib")
    write_json(outdir / "run_metadata.json", {"status": "PASS", "species": SPECIES[args.species]["name"], "model": "L2 LogisticRegression", "selected_C": selected["C"], "selection_metric": "validation_auroc, then validation_auprc, then lower C", "matrix": str(args.matrix.resolve()), "matrix_sha256": sha256_file(args.matrix), "feature_qc": feature_qc, "zero_variance_features": int((scaler.var_ == 0).sum()), "python_platform": platform.platform(), "sklearn_version": sklearn.__version__, "test_used_for_training_or_selection": False})
    (outdir / "TRAINING_COMPLETE").write_text("TRAINING_COMPLETE=PASS\n")
    print("TRAINING_COMPLETE=PASS")
    for row in metric_rows:
        print(f"METRIC\t{row['split']}\tauroc={row['auroc']:.6f}\tauprc={row['auprc']:.6f}")


if __name__ == "__main__":
    main()
