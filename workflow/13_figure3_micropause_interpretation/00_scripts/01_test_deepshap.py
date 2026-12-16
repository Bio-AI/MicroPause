#!/usr/bin/env python3

import argparse
import hashlib
import random
import runpy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from scipy.stats import spearmanr


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

F2 = ROOT / "12_figure2_micropause_prediction"

WORK = ROOT / "13_figure3_micropause_interpretation"

OUT = WORK / "01_deepshap_qc"

CORE = F2 / "00_scripts/02_train_micropause.py"

SPECIES = ["ecoli", "bsub"]
SEEDS = [1, 2, 3]

LENGTH = 101
EXPECTED_PARAMETERS = 129409

BACKGROUND_SEED = 20261211
PILOT_SEED = 20261212

PILOT_PAIRS = 32

ADDITIVITY_TOL = 1e-3
PREDICTION_TOL = 1e-5

COORDINATES = np.r_[
    np.arange(-51, 0),
    np.arange(1, 51)
]

EXPECTED_COUNTS = {
    "ecoli": {
        "train": 129816,
        "val": 29878,
        "test": 28588
    },
    "bsub": {
        "train": 38078,
        "val": 9974,
        "test": 8268
    }
}


# ============================================================
# 2. Helpers
# ============================================================

def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


class LogitWrapper(nn.Module):

    def __init__(self, model):

        super().__init__()
        self.model = model

    def forward(self, x):

        return self.model(x).reshape(-1, 1)


def predict(model, x):

    model.eval()

    with torch.no_grad():
        return (
            model(x)
            .reshape(-1)
            .cpu()
            .numpy()
        )


def position_profile(scores):

    return np.abs(scores).mean(axis=0)


def nucleotide_profile(scores, onehot):

    # Conditional mean position contribution
    # according to the observed nucleotide.

    result = np.full((4, LENGTH), np.nan)

    for b in range(4):
        for j in range(LENGTH):

            mask = onehot[:, b, j] == 1

            # Avoid unstable estimates from
            # extremely rare bases in the pilot.
            if mask.sum() >= 5:
                result[b, j] = scores[mask, j].mean()

    return result


def compare_profiles(a, b):

    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()

    valid = np.isfinite(a) & np.isfinite(b)

    return float(
        spearmanr(a[valid], b[valid]).statistic
    )


# ============================================================
# 3. Prepare identical pilot and background sequences
# ============================================================

def prepare_data(species, encode):

    path = (
        F2 / "01_cleaned_datasets"
        / f"{species}_matched_201bp_cleaned.tsv.gz"
    )

    df = pd.read_csv(
        path,
        sep="\t",
        dtype={"pair_id": str}
    )

    assert (
        df["split"].value_counts().to_dict()
        == EXPECTED_COUNTS[species]
    )

    assert set(df["label"]) == {0, 1}

    assert df["sequence_201bp"].str.fullmatch(
        r"[ACGT]{201}"
    ).all()

    assert not df.duplicated(
        ["pair_id", "label"]
    ).any()

    pair_qc = df.groupby("pair_id").agg(
        n=("label", "size"),
        label_sum=("label", "sum"),
        n_splits=("split", "nunique")
    )

    assert pair_qc["n"].eq(2).all()
    assert pair_qc["label_sum"].eq(1).all()
    assert pair_qc["n_splits"].eq(1).all()

    train_ids = sorted(
        df.loc[
            df["split"].eq("train"),
            "pair_id"
        ].unique()
    )

    val_ids = sorted(
        df.loc[
            df["split"].eq("val"),
            "pair_id"
        ].unique()
    )

    # 300 distinct training pairs:
    # first 200 pairs for nested backgrounds;
    # last 100 pairs for independent BG200.

    bg_ids = random.Random(
        BACKGROUND_SEED
    ).sample(train_ids, 300)

    pilot_ids = random.Random(
        PILOT_SEED
    ).sample(val_ids, PILOT_PAIRS)

    indexed = df.set_index(
        ["pair_id", "label"],
        drop=False
    )

    def select(ids):

        keys = pd.MultiIndex.from_product(
            [ids, [0, 1]],
            names=["pair_id", "label"]
        )

        return indexed.loc[keys].reset_index(
            drop=True
        )

    pilot = select(pilot_ids)

    backgrounds = {
        "BG100": select(bg_ids[:50]),
        "BG200": select(bg_ids[:100]),
        "BG400": select(bg_ids[:200]),
        "BG200_independent": select(bg_ids[200:300])
    }

    assert pilot["split"].eq("val").all()

    for name, bg in backgrounds.items():

        assert bg["split"].eq("train").all()

        assert bg["label"].sum() * 2 == len(bg)

        assert not (
            set(bg["pair_id"])
            & set(pilot["pair_id"])
        )

    assert not (
        set(backgrounds["BG400"]["pair_id"])
        & set(
            backgrounds["BG200_independent"]["pair_id"]
        )
    )

    # Save the exact sampled sequences.
    # Both environments must reproduce the same rows.

    records = []

    for name, part in [
        ("pilot_validation", pilot),
        *backgrounds.items()
    ]:

        sub = part[
            ["pair_id", "split", "label", "sequence_201bp"]
        ].copy()

        sub.insert(0, "group", name)

        records.append(sub)

    manifest = pd.concat(
        records,
        ignore_index=True
    )

    manifest_path = OUT / f"{species}_pilot_inputs.tsv.gz"

    if manifest_path.exists():

        old = pd.read_csv(
            manifest_path,
            sep="\t",
            dtype={"pair_id": str}
        )

        assert old.equals(manifest), \
            "Pilot input manifest mismatch"

    else:

        manifest.to_csv(
            manifest_path,
            sep="\t",
            index=False
        )

    def tensor(part):

        arr = encode(
            part["sequence_201bp"].tolist(),
            LENGTH
        )

        arr = np.ascontiguousarray(
            arr, dtype=np.float32
        )

        assert arr.shape == (
            len(part), 4, LENGTH
        )

        assert np.isin(arr, [0, 1]).all()
        assert (arr.sum(axis=1) == 1).all()

        return torch.from_numpy(arr)

    x = tensor(pilot)

    bg_tensors = {
        name: tensor(part)
        for name, part in backgrounds.items()
    }

    print(
        f"{species}: dataset and sampling QC PASS",
        flush=True
    )

    return path, pilot, x, bg_tensors


# ============================================================
# 4. Load original model and reproduce validation predictions
# ============================================================

def load_model(
    species, seed, MicroPause, pilot, x
):

    directory = (
        F2 / "02_training_results"
        / f"{species}_L101_seed{seed}"
    )

    checkpoint_path = directory / "best_model.pt"

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    assert checkpoint["species"] == species
    assert checkpoint["seed"] == seed
    assert checkpoint["length_bp"] == LENGTH

    native = MicroPause(LENGTH)

    native.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    native.eval()

    assert sum(
        p.numel() for p in native.parameters()
    ) == EXPECTED_PARAMETERS

    model = LogitWrapper(native).eval()

    native_logits = predict(native, x)
    wrapper_logits = predict(model, x)

    np.testing.assert_allclose(
        native_logits,
        wrapper_logits,
        rtol=0,
        atol=1e-7
    )

    saved = pd.read_csv(
        directory / "best_validation_predictions.tsv.gz",
        sep="\t",
        dtype={"pair_id": str}
    )

    current = pilot[
        ["pair_id", "label"]
    ].copy()

    current["reproduced_probability"] = (
        torch.sigmoid(
            torch.from_numpy(wrapper_logits)
        ).numpy()
    )

    merged = current.merge(
        saved[
            ["pair_id", "label", "pause_probability"]
        ],
        on=["pair_id", "label"],
        validate="one_to_one"
    )

    assert len(merged) == len(pilot)

    error = np.abs(
        merged["reproduced_probability"]
        - merged["pause_probability"]
    ).max()

    assert error <= PREDICTION_TOL, \
        f"Validation prediction replay failed: {error}"

    return model, checkpoint_path, float(error)


# ============================================================
# 5. Attribution implementations
# ============================================================

def calculate(model, x, bg, engine):

    start = time.perf_counter()

    logits = predict(model, x)

    baseline = float(
        predict(model, bg).mean()
    )

    onehot = x.numpy()

    if engine == "shap":

        import shap

        explainer = shap.DeepExplainer(
            model, bg
        )

        values = explainer.shap_values(
            x,
            check_additivity=True
        )

        if isinstance(values, list):

            assert len(values) == 1
            values = values[0]

        values = np.asarray(values)

        if values.ndim == 4:
            assert values.shape[-1] == 1
            values = values[..., 0]

        assert values.shape == tuple(x.shape)
        assert np.isfinite(values).all()

        # Total contribution at each DNA position.
        position_scores = values.sum(axis=1)

        expected = float(
            np.asarray(
                explainer.expected_value
            ).ravel()[0]
        )

        assert abs(expected - baseline) <= 1e-5

        raw_values = values

    else:

        from tangermeme.deep_lift_shap import (
            deep_lift_shap
        )

        references = (
            bg.unsqueeze(0)
            .expand(len(x), -1, -1, -1)
            .contiguous()
        )

        hypothetical = deep_lift_shap(
            model=model,
            X=x,
            target=0,
            batch_size=32,
            references=references,
            n_shuffles=len(bg),
            hypothetical=True,
            warning_threshold=ADDITIVITY_TOL,
            print_convergence_deltas=False,
            only_warn=False,
            dtype=torch.float32,
            device="cpu",
            random_state=BACKGROUND_SEED,
            verbose=False
        )

        hypothetical = (
            hypothetical.detach().cpu().numpy()
        )

        assert hypothetical.shape == tuple(x.shape)
        assert np.isfinite(hypothetical).all()

        observed = hypothetical * onehot

        position_scores = observed.sum(axis=1)

        raw_values = hypothetical

    reconstructed = (
        baseline
        + position_scores.astype(np.float64).sum(axis=1)
    )

    error = np.abs(logits - reconstructed)

    assert np.isfinite(error).all()

    assert error.max() <= ADDITIVITY_TOL, \
        f"Additivity failed: {error.max()}"

    elapsed = time.perf_counter() - start

    return {
        "raw": raw_values,
        "position_scores": position_scores,
        "position_profile": position_profile(
            position_scores
        ),
        "nucleotide_profile": nucleotide_profile(
            position_scores, onehot
        ),
        "baseline": baseline,
        "max_error": float(error.max()),
        "mean_error": float(error.mean()),
        "seconds": elapsed
    }


# ============================================================
# 6. Main pilot
# ============================================================

def run_pilot(engine):

    core = runpy.run_path(str(CORE))

    MicroPause = core["MicroPause"]
    encode = core["encode"]

    records = []

    print("Engine:", engine)
    print("PyTorch:", torch.__version__)

    for species in SPECIES:

        path, pilot, x, backgrounds = prepare_data(
            species, encode
        )

        data_hash = sha256(path)

        for seed in SEEDS:

            # SHAP serves as the independent
            # implementation check for seed 1.
            if engine == "shap" and seed != 1:
                continue

            model, checkpoint, replay_error = load_model(
                species, seed, MicroPause, pilot, x
            )

            # Background sensitivity:
            # seed 1 of both species.
            # Remaining seeds: BG200 compatibility QC.
            if engine == "tangermeme" and seed == 1:

                settings = list(backgrounds)

            else:

                settings = ["BG200"]

            checkpoint_hash = sha256(checkpoint)

            for name in settings:

                bg = backgrounds[name]

                result = calculate(
                    model, x, bg, engine
                )

                np.savez_compressed(
                    OUT / (
                        f"{species}_seed{seed}_"
                        f"{engine}_{name}.npz"
                    ),
                    pair_id=pilot["pair_id"].to_numpy(
                        dtype=str
                    ),
                    label=pilot["label"].to_numpy(),
                    onehot=x.numpy(),
                    coordinates=COORDINATES,
                    raw=result["raw"],
                    position_scores=result[
                        "position_scores"
                    ],
                    position_profile=result[
                        "position_profile"
                    ],
                    nucleotide_profile=result[
                        "nucleotide_profile"
                    ],
                    baseline=result["baseline"]
                )

                row = {
                    "species": species,
                    "seed": seed,
                    "engine": engine,
                    "background": name,
                    "background_n": len(bg),
                    "pilot_n": len(x),
                    "baseline_logit": result["baseline"],
                    "prediction_replay_max_error":
                        replay_error,
                    "additivity_max_error":
                        result["max_error"],
                    "additivity_mean_error":
                        result["mean_error"],
                    "runtime_seconds": result["seconds"],
                    "dataset_sha256": data_hash,
                    "checkpoint_sha256": checkpoint_hash,
                    "core_sha256": sha256(CORE),
                    "status": "PASS"
                }

                records.append(row)

                print(
                    species,
                    f"seed={seed}",
                    engine,
                    name,
                    f"baseline={result['baseline']:.6f}",
                    f"additivity_max={result['max_error']:.3e}",
                    f"seconds={result['seconds']:.2f}",
                    "PASS",
                    flush=True
                )

                pd.DataFrame(records).to_csv(
                    OUT / f"{engine}_pilot_qc.tsv",
                    sep="\t",
                    index=False
                )


# ============================================================
# 7. Background and implementation comparisons
# ============================================================

def compare_results():

    rows = []

    def read(species, engine, bg):

        return np.load(
            OUT / (
                f"{species}_seed1_"
                f"{engine}_{bg}.npz"
            ),
            allow_pickle=False
        )

    for species in SPECIES:

        reference = read(
            species, "tangermeme", "BG200"
        )

        comparisons = [
            ("background", "tangermeme", "BG100"),
            ("background", "tangermeme", "BG400"),
            (
                "background",
                "tangermeme",
                "BG200_independent"
            ),
            ("implementation", "shap", "BG200")
        ]

        for comparison, engine, bg in comparisons:

            other = read(species, engine, bg)

            for key in ["pair_id", "label", "onehot"]:

                assert np.array_equal(
                    reference[key],
                    other[key]
                )

            a = reference["position_scores"]
            b = other["position_scores"]

            relative_l1 = (
                np.abs(a - b).sum()
                / max(np.abs(a).sum(), 1e-12)
            )

            rows.append({
                "species": species,
                "comparison": comparison,
                "reference": "tangermeme_BG200",
                "alternative": f"{engine}_{bg}",
                "baseline_logit_difference": float(
                    other["baseline"]
                    - reference["baseline"]
                ),
                "position_spearman": compare_profiles(
                    reference["position_profile"],
                    other["position_profile"]
                ),
                "nucleotide_spearman": compare_profiles(
                    reference["nucleotide_profile"],
                    other["nucleotide_profile"]
                ),
                "individual_position_spearman":
                    compare_profiles(a, b),
                "relative_L1_difference": relative_l1,
                "max_abs_position_difference":
                    np.abs(a - b).max()
            })

    summary = pd.DataFrame(rows)

    summary.to_csv(
        OUT / "pilot_stability_summary.tsv",
        sep="\t",
        index=False
    )

    print("\n===== PILOT STABILITY =====")

    print(summary.to_string(index=False))

    print("\nAll pilot comparisons completed.")
    print("No test sequence was attributed.")
    print("No model retraining performed.")
    print("DEEPSHAP PILOT QC COMPLETED")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--engine",
        required=True,
        choices=["shap", "tangermeme", "compare"]
    )

    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)

    if args.engine == "compare":

        compare_results()

    else:

        run_pilot(args.engine)


if __name__ == "__main__":

    main()
