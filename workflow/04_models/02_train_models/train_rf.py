#!/usr/bin/env python3
"""Train the formal Random Forest on one frozen handcrafted feature matrix."""

import argparse
import platform
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier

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
    parameters = {"n_estimators": 500, "random_state": 42, "n_jobs": -1, "max_features": "sqrt", "bootstrap": True, "criterion": "gini", "min_samples_leaf": 1, "class_weight": None}
    model = RandomForestClassifier(**parameters)
    model.fit(x[indices["train"]], y[indices["train"]])
    scores = {name: model.predict_proba(x[row_index])[:, 1] for name, row_index in indices.items()}
    metric_rows = [metrics(name, y[indices[name]], scores[name]) for name in ("train", "val", "test")]
    write_tsv(outdir / "metrics.tsv", metric_rows, list(metric_rows[0]))
    predictions = prediction_rows(metadata, indices, scores, "rf_score")
    write_tsv(outdir / "predictions_all_splits.tsv", predictions, list(predictions[0]))
    importance_rows = [{"feature_index": i, "feature_name": name, "gini_importance": float(value)} for i, (name, value) in enumerate(zip(names, model.feature_importances_))]
    write_tsv(outdir / "feature_importance.tsv", importance_rows, list(importance_rows[0]))
    joblib.dump(model, outdir / "random_forest.joblib")
    write_json(outdir / "run_metadata.json", {"status": "PASS", "species": SPECIES[args.species]["name"], "model": "RandomForestClassifier", "parameters": parameters, "matrix": str(args.matrix.resolve()), "matrix_sha256": sha256_file(args.matrix), "feature_qc": feature_qc, "python_platform": platform.platform(), "sklearn_version": sklearn.__version__, "test_used_for_training_or_selection": False})
    (outdir / "TRAINING_COMPLETE").write_text("TRAINING_COMPLETE=PASS\n")
    print("TRAINING_COMPLETE=PASS")
    for row in metric_rows:
        print(f"METRIC\t{row['split']}\tauroc={row['auroc']:.6f}\tauprc={row['auprc']:.6f}")


if __name__ == "__main__":
    main()
