#!/usr/bin/env python3
"""Evaluate frozen MicroPause+HC models at 101 bp on held-out tests."""

import csv
import gzip
import os
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = (Path(__file__).resolve().parents[2] / '12_figure2_micropause_prediction')
DATA = ROOT / "01_cleaned_datasets"
HC_MODELS = ROOT / "06_figure2c_feature_ablation"

RAW_METRICS = (
    ROOT / "04_figure2b_test_evaluation/figure2b_test_metrics.tsv"
)

OUT_METRICS = HC_MODELS / "figure2c_test_metrics.tsv"
OUT_PRED = HC_MODELS / "figure2c_test_predictions.tsv.gz"

EXPECTED_TEST = {"ecoli": 28588, "bsub": 8268}


def load_partitions(species):
    p = DATA / f"{species}_matched_201bp_cleaned.tsv.gz"

    df = pd.read_csv(
        p,
        sep="\t",
        usecols=[
            "pair_id", "split", "label", "sequence_201bp"
        ],
        dtype={
            "pair_id": str,
            "split": str,
            "label": "int8",
            "sequence_201bp": str,
        },
    )

    val = df.loc[
        df["split"].eq("val")
    ].reset_index(drop=True)

    test = df.loc[
        df["split"].eq("test")
    ].reset_index(drop=True)

    if (
        len(test) != EXPECTED_TEST[species]
        or test["label"].sum() != len(test) // 2
    ):
        raise RuntimeError(
            f"{species}: unexpected test counts"
        )

    if (
        not val["sequence_201bp"]
        .str.fullmatch("[ACGT]{201}").all()
        or not test["sequence_201bp"]
        .str.fullmatch("[ACGT]{201}").all()
    ):
        raise RuntimeError(
            f"{species}: invalid DNA"
        )

    pair_qc = test.groupby("pair_id")["label"].agg(
        ["size", "sum"]
    )

    if not (
        (pair_qc["size"] == 2)
        & (pair_qc["sum"] == 1)
    ).all():
        raise RuntimeError(
            f"{species}: positive-negative test pairs do not match"
        )

    return val, test


def predict(model, dna, hc, batch_size=1024):
    out = []
    model.eval()

    with torch.inference_mode():
        for start in range(0, len(dna), batch_size):
            a = torch.from_numpy(
                dna[start:start + batch_size]
            )
            b = torch.from_numpy(
                hc[start:start + batch_size]
            )

            logits = model(a, b)
            out.append(
                torch.sigmoid(logits)
                .cpu().numpy().reshape(-1)
            )

    scores = np.concatenate(out)

    if (
        not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
    ):
        raise RuntimeError(
            "Invalid predicted probabilities"
        )

    return scores


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)

    module = runpy.run_path(
        str(ROOT / "00_scripts/09_train_micropause_hc.py")
    )

    BaseClass, dna_encode, _ = (
        module["load_base_functions"]()
    )

    make_hc = module["make_hc"]
    HC_NAMES = module["HC_NAMES"]
    HCClass = module["MicroPauseHC"]

    raw = pd.read_csv(
        RAW_METRICS,
        sep="\t",
        dtype={"seed": str},
        keep_default_na=False,
    )

    results = []
    predictions = []

    for species in ("ecoli", "bsub"):
        validation, test = load_partitions(species)

        seq_val = validation["sequence_201bp"].tolist()
        seq_test = test["sequence_201bp"].tolist()

        dna_val = np.ascontiguousarray(
            dna_encode(seq_val, 101),
            dtype=np.float32,
        )
        dna_test = np.ascontiguousarray(
            dna_encode(seq_test, 101),
            dtype=np.float32,
        )

        hc_val_raw = make_hc(seq_val)
        hc_test_raw = make_hc(seq_test)

        if (
            dna_val.shape != (len(validation), 4, 101)
            or dna_test.shape != (len(test), 4, 101)
        ):
            raise RuntimeError(
                "Expected real 4x101 DNA input, without padding"
            )

        for seed in (1, 2, 3):
            folder = (
                HC_MODELS
                / f"{species}_L101_seed{seed}"
            )

            ck = torch.load(
                folder / "best_model.pt",
                map_location="cpu",
                weights_only=True,
            )

            vm = pd.read_csv(
                folder / "validation_metrics.tsv",
                sep="\t",
            )

            if (
                len(vm) != 1
                or (
                    ck["species"],
                    ck["length_bp"],
                    ck["seed"],
                ) != (species, 101, seed)
            ):
                raise RuntimeError(
                    f"{species} seed {seed}: checkpoint mismatch"
                )

            if (
                ck["hc_feature_names"] != HC_NAMES
                or len(HC_NAMES) != 68
            ):
                raise RuntimeError(
                    f"{species} seed {seed}: HC definitions changed"
                )

            if int(vm.loc[0, "best_epoch"]) != int(
                ck["best_epoch"]
            ):
                raise RuntimeError(
                    f"{species} seed {seed}: best epoch mismatch"
                )

            if (
                int(vm.loc[0, "trainable_parameters"]) != 129477
                or int(vm.loc[0, "handcrafted_features"]) != 68
            ):
                raise RuntimeError(
                    "Unexpected HC architecture"
                )

            mean = np.asarray(
                ck["hc_scaler_mean"],
                dtype=np.float64,
            )
            scale = np.asarray(
                ck["hc_scaler_scale"],
                dtype=np.float64,
            )

            if (
                mean.shape != (68,)
                or scale.shape != (68,)
                or not np.isfinite(mean).all()
                or not np.isfinite(scale).all()
                or (scale <= 0).any()
            ):
                raise RuntimeError(
                    "Invalid train-only HC scaler"
                )

            hc_val = np.ascontiguousarray(
                (hc_val_raw - mean) / scale,
                dtype=np.float32,
            )
            hc_test = np.ascontiguousarray(
                (hc_test_raw - mean) / scale,
                dtype=np.float32,
            )

            model = HCClass(BaseClass)

            model.load_state_dict(
                ck["model_state_dict"],
                strict=True,
            )
            model.eval()

            # Verify predictions on validation data first.
            val_prob = predict(model, dna_val, hc_val)

            saved_val = pd.read_csv(
                folder / "best_validation_predictions.tsv.gz",
                sep="\t",
                dtype={"pair_id": str},
            )

            if (
                len(saved_val) != len(validation)
                or not np.array_equal(
                    saved_val["pair_id"].to_numpy(),
                    validation["pair_id"].to_numpy(),
                )
                or not np.array_equal(
                    saved_val["label"].to_numpy(),
                    validation["label"].to_numpy(),
                )
                or not np.allclose(
                    val_prob,
                    saved_val["pause_probability"].to_numpy(),
                    atol=1e-5,
                    rtol=0,
                )
            ):
                raise RuntimeError(
                    f"{species} seed {seed}: validation replay mismatch"
                )

            val_ap = average_precision_score(
                validation["label"],
                val_prob,
            )
            val_auc = roc_auc_score(
                validation["label"],
                val_prob,
            )

            if (
                abs(
                    val_ap - vm.loc[0, "validation_AUPRC"]
                ) > 1e-5
                or abs(
                    val_auc - vm.loc[0, "validation_AUROC"]
                ) > 1e-5
            ):
                raise RuntimeError(
                    f"{species} seed {seed}: validation metrics mismatch"
                )

            print(
                f"VALIDATION REPLAY PASS: {species} seed {seed}",
                flush=True,
            )

            # Final held-out test evaluation.
            prob = predict(model, dna_test, hc_test)

            ap = float(
                average_precision_score(
                    test["label"], prob
                )
            )
            auc = float(
                roc_auc_score(
                    test["label"], prob
                )
            )

            baseline = raw.loc[
                (raw["species"] == species)
                & (raw["length_bp"] == 101)
                & (raw["model"] == "MicroPause")
                & (raw["seed"] == str(seed))
            ]

            if (
                len(baseline) != 1
                or int(
                    baseline.iloc[0]["test_rows"]
                ) != len(test)
            ):
                raise RuntimeError(
                    f"{species} seed {seed}: raw baseline mismatch"
                )

            base_ap = float(
                baseline.iloc[0]["test_AUPRC"]
            )
            base_auc = float(
                baseline.iloc[0]["test_AUROC"]
            )

            results.append({
                "species": species,
                "length_bp": 101,
                "model": "MicroPause+HC",
                "seed": seed,
                "test_AUPRC": ap,
                "test_AUROC": auc,
                "test_rows": len(test),
                "test_positives": int(test["label"].sum()),
                "test_negatives": int(
                    len(test) - test["label"].sum()
                ),
            })

            predictions.extend(
                (
                    species,
                    101,
                    "MicroPause+HC",
                    seed,
                    pid,
                    int(y),
                    f"{float(p):.10g}",
                )
                for pid, y, p in zip(
                    test["pair_id"],
                    test["label"],
                    prob,
                )
            )

            print(
                f"TEST {species} seed {seed}: "
                f"raw AUPRC={base_ap:.6f}, "
                f"HC={ap:.6f}, "
                f"delta_AUPRC={ap - base_ap:+.6f}; "
                f"raw AUROC={base_auc:.6f}, "
                f"HC={auc:.6f}, "
                f"delta_AUROC={auc - base_auc:+.6f}",
                flush=True,
            )

    if (
        len(results) != 6
        or len(predictions)
        != 3 * sum(EXPECTED_TEST.values())
    ):
        raise RuntimeError(
            "Incomplete Figure 2C output"
        )

    # Write only the two formal outputs.
    HC_MODELS.mkdir(parents=True, exist_ok=True)

    tmp_m = HC_MODELS / "figure2c_test_metrics.tsv.tmp"
    tmp_p = HC_MODELS / "figure2c_test_predictions.tsv.gz.tmp"

    try:
        pd.DataFrame(results).to_csv(
            tmp_m,
            sep="\t",
            index=False,
        )

        with gzip.open(
            tmp_p, "wt", newline=""
        ) as f:
            writer = csv.writer(
                f,
                delimiter="\t",
                lineterminator="\n",
            )

            writer.writerow([
                "species",
                "length_bp",
                "model",
                "seed",
                "pair_id",
                "label",
                "pause_probability",
            ])
            writer.writerows(predictions)

        os.replace(tmp_p, OUT_PRED)
        os.replace(tmp_m, OUT_METRICS)

    finally:
        tmp_m.unlink(missing_ok=True)
        tmp_p.unlink(missing_ok=True)

    print(
        "FIGURE 2C TEST EVALUATION: PASS "
        "(6 HC models; 101 bp only)",
        flush=True,
    )
    print("Metrics:", OUT_METRICS)
    print("Predictions:", OUT_PRED)


if __name__ == "__main__":
    main()
