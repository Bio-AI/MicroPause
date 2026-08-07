#!/usr/bin/env python3
"""Build a consistent CNN within/cross-species performance matrix and figure."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score


SEEDS = (42, 1, 2)
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 20260804
EXPECTED_TEST = {"ecoli": 10465, "bsubtilis": 6551}
SPECIES_LABEL = {"ecoli": "E. coli", "bsubtilis": "B. subtilis"}

ECOLI_RESULTS = Path("/data/szhao_data/03_Bacterial/results")
BSUB_RESULTS = Path("/data/szhao_data/03_Bacterial/species/bsubtilis/results")
OUTROOT = BSUB_RESULTS / "cross_species_prediction/cnn_within_cross_matrix_mean_score_v1"
CROSS_ROOT = BSUB_RESULTS / "cross_species_prediction/rf_lr_cnn_strict500_frozen_v1"
CROSS_PREDICTIONS = CROSS_ROOT / "predictions_long.tsv.gz"
CROSS_METRICS = CROSS_ROOT / "metrics_seed_and_mean_score.tsv"

WITHIN_FILES = {
    "ecoli": {
        seed: ECOLI_RESULTS / f"model_cnn/seqonly201_strict500_seed{seed}_v1/predictions_all_splits.tsv"
        for seed in SEEDS
    },
    "bsubtilis": {
        seed: BSUB_RESULTS / f"model_cnn/seqonly201_strict500_seed{seed}_v1/predictions_all_splits.tsv"
        for seed in SEEDS
    },
}


def atomic_tsv(frame: pd.DataFrame, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    compression = "gzip" if path.suffix == ".gz" else None
    frame.to_csv(temp, sep="\t", index=False, compression=compression)
    os.replace(temp, path)


def atomic_json(payload: dict, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_reference(reference: pd.DataFrame, current: pd.DataFrame, label: str) -> None:
    for column in ("window_id", "y_true", "genomic_block_id"):
        if not reference[column].astype(str).equals(current[column].astype(str)):
            raise RuntimeError(f"Prediction alignment differs for {label}: {column}")


def load_within(species: str) -> pd.DataFrame:
    reference = None
    scores = []
    for seed in SEEDS:
        path = WITHIN_FILES[species][seed]
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_csv(
            path,
            sep="\t",
            usecols=["window_id", "split", "y_binary", "genomic_block_id", "cnn_score"],
        )
        frame = frame.loc[frame["split"] == "test"].copy()
        frame = frame.rename(columns={"y_binary": "y_true", "cnn_score": "score"})
        frame = frame.sort_values("window_id").reset_index(drop=True)
        if len(frame) != EXPECTED_TEST[species]:
            raise RuntimeError(f"Unexpected {species} Test n for seed {seed}: {len(frame)}")
        if frame["window_id"].duplicated().any():
            raise RuntimeError(f"Duplicate within-species IDs: {species}, seed {seed}")
        if reference is None:
            reference = frame[["window_id", "y_true", "genomic_block_id"]].copy()
        else:
            check_reference(reference, frame, f"within {species} seed {seed}")
        scores.append(frame["score"].astype(float).to_numpy())
    assert reference is not None
    reference["score"] = np.mean(np.vstack(scores), axis=0)
    reference["train_species"] = species
    reference["test_species"] = species
    reference["evaluation_type"] = "within_species"
    return reference


def load_cross() -> dict[tuple[str, str], pd.DataFrame]:
    if not CROSS_PREDICTIONS.is_file():
        raise FileNotFoundError(CROSS_PREDICTIONS)
    raw = pd.read_csv(CROSS_PREDICTIONS, sep="\t")
    raw = raw.loc[
        (raw["model"] == "CNN") & raw["seed"].astype(str).isin([str(seed) for seed in SEEDS])
    ].copy()
    output = {}
    for direction, train_species, test_species in (
        ("ecoli_to_bsubtilis", "ecoli", "bsubtilis"),
        ("bsubtilis_to_ecoli", "bsubtilis", "ecoli"),
    ):
        subset = raw.loc[raw["direction"] == direction].copy()
        reference = None
        scores = []
        for seed in SEEDS:
            frame = subset.loc[subset["seed"].astype(str) == str(seed)].copy()
            frame = frame.sort_values("window_id").reset_index(drop=True)
            if len(frame) != EXPECTED_TEST[test_species]:
                raise RuntimeError(f"Unexpected cross Test n: {direction}, seed {seed}, n={len(frame)}")
            if frame["window_id"].duplicated().any():
                raise RuntimeError(f"Duplicate cross IDs: {direction}, seed {seed}")
            frame = frame[["window_id", "y_true", "genomic_block_id", "score"]]
            if reference is None:
                reference = frame[["window_id", "y_true", "genomic_block_id"]].copy()
            else:
                check_reference(reference, frame, f"cross {direction} seed {seed}")
            scores.append(frame["score"].astype(float).to_numpy())
        assert reference is not None
        reference["score"] = np.mean(np.vstack(scores), axis=0)
        reference["train_species"] = train_species
        reference["test_species"] = test_species
        reference["evaluation_type"] = "zero_shot_transfer"
        output[(train_species, test_species)] = reference
    return output


def metric_record(frame: pd.DataFrame) -> dict:
    y = frame["y_true"].astype(np.int8).to_numpy()
    score = frame["score"].astype(float).to_numpy()
    prevalence = float(np.mean(y == 1))
    auprc = float(average_precision_score(y, score))
    return {
        "train_species": str(frame["train_species"].iloc[0]),
        "test_species": str(frame["test_species"].iloc[0]),
        "evaluation_type": str(frame["evaluation_type"].iloc[0]),
        "aggregation": "mean_score_seeds42_1_2",
        "n_seeds": len(SEEDS),
        "n": int(len(y)),
        "positive": int(np.sum(y == 1)),
        "negative": int(np.sum(y == 0)),
        "prevalence": prevalence,
        "auroc": float(roc_auc_score(y, score)),
        "auprc": auprc,
        "auprc_minus_prevalence": auprc - prevalence,
    }


def bootstrap_indices(reference: pd.DataFrame) -> list[np.ndarray]:
    block_ids = reference["genomic_block_id"].astype(str).to_numpy()
    blocks = np.array(sorted(np.unique(block_ids)))
    members = {block: np.flatnonzero(block_ids == block) for block in blocks}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return [
        np.concatenate([members[block] for block in rng.choice(blocks, size=len(blocks), replace=True)])
        for _ in range(BOOTSTRAP_REPLICATES)
    ]


def ci_table(replicates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["train_species", "test_species", "evaluation_type"]
    for key, group in replicates.groupby(keys, sort=False):
        base = dict(zip(keys, key))
        for metric in ("auroc", "auprc", "auprc_minus_prevalence"):
            values = group[metric].astype(float).to_numpy()
            rows.append(
                {
                    **base,
                    "metric": metric,
                    "bootstrap_replicates": len(values),
                    "bootstrap_unit": "target_genomic_block50kb",
                    "ci_lower_2.5pct": float(np.quantile(values, 0.025)),
                    "ci_upper_97.5pct": float(np.quantile(values, 0.975)),
                    "bootstrap_mean": float(np.mean(values)),
                    "bootstrap_sd": float(np.std(values, ddof=1)),
                }
            )
    return pd.DataFrame(rows)


def validate_formal_cross(metrics: pd.DataFrame) -> None:
    formal = pd.read_csv(CROSS_METRICS, sep="\t")
    formal = formal.loc[formal["model"] == "CNN_mean_score"].copy()
    if len(formal) != 2:
        raise RuntimeError("Expected two formal CNN_mean_score rows")
    for _, row in formal.iterrows():
        current = metrics.loc[
            (metrics["train_species"] == row["source_species"])
            & (metrics["test_species"] == row["target_species"])
        ].iloc[0]
        for metric in ("auroc", "auprc"):
            if not np.isclose(float(current[metric]), float(row[metric]), atol=1e-12, rtol=0):
                raise RuntimeError(f"Cross metric differs from formal result: {row['direction']} {metric}")


def draw_matrix(metrics: pd.DataFrame, output_dir: Path, profile: str) -> list[str]:
    ppt = profile == "ppt"
    figsize = (12.0, 6.4) if ppt else (7.2, 4.2)
    base_font = 15.0 if ppt else 8.0
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": base_font,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fig.subplots_adjust(left=0.10, right=0.91, bottom=0.22, top=0.74, wspace=0.30)
    order = ("ecoli", "bsubtilis")
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "pausing_blue", ("#EEF4F8", "#AFCBDD", "#5A99BF", "#1D5D88")
    )
    norm = mcolors.Normalize(vmin=0.50, vmax=0.90)
    image = None
    for panel, (ax, metric, title) in enumerate(zip(axes, ("auroc", "auprc"), ("AUROC", "AUPRC"))):
        matrix = np.zeros((2, 2), dtype=float)
        for i, test_species in enumerate(order):
            for j, train_species in enumerate(order):
                row = metrics.loc[
                    (metrics["train_species"] == train_species)
                    & (metrics["test_species"] == test_species)
                ]
                if len(row) != 1:
                    raise RuntimeError(f"Missing matrix cell: train={train_species}, test={test_species}")
                matrix[i, j] = float(row.iloc[0][metric])
        image = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="equal")
        ax.set_xticks((0, 1), [SPECIES_LABEL[key] for key in order])
        ax.set_yticks((0, 1), [SPECIES_LABEL[key] for key in order])
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.set_xlabel("Training species", labelpad=11, fontweight="bold")
        ax.set_ylabel("Test species", labelpad=12, fontweight="bold")
        ax.tick_params(length=0)
        ax.set_title(f"{chr(97 + panel)}   {title}", loc="left", pad=55, fontweight="bold", fontsize=base_font + 3)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i, test_species in enumerate(order):
            for j, train_species in enumerate(order):
                value = matrix[i, j]
                rgba = cmap(norm(value))
                luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                text_color = "white" if luminance < 0.56 else "#15221F"
                label = "within species" if i == j else "zero-shot transfer"
                ax.text(j, i - 0.07, f"{value:.3f}", ha="center", va="center", color=text_color,
                        fontsize=base_font + 6, fontweight="bold")
                ax.text(j, i + 0.23, label, ha="center", va="center", color=text_color,
                        fontsize=base_font - 1.5)
                rect = plt.Rectangle(
                    (j - 0.49, i - 0.49),
                    0.98,
                    0.98,
                    fill=False,
                    edgecolor="#183A50" if i == j else "white",
                    linewidth=2.2 if i == j else 1.2,
                    linestyle="-" if i == j else (0, (3, 2)),
                )
                ax.add_patch(rect)
    assert image is not None
    cbar_ax = fig.add_axes([0.925, 0.25, 0.017, 0.45])
    cbar = fig.colorbar(image, cax=cbar_ax)
    cbar.set_label("Target-Test performance", rotation=90, labelpad=10)
    cbar.set_ticks((0.50, 0.60, 0.70, 0.80, 0.90))
    fig.suptitle(
        "CNN performance matrix: within- and cross-species generalization",
        x=0.10,
        y=0.975,
        ha="left",
        fontsize=base_font + 5,
        fontweight="bold",
    )
    fig.text(
        0.10,
        0.875,
        "Within-species prediction remains strongest; transfer is above random but directionally asymmetric.",
        ha="left",
        fontsize=base_font + 0.5,
        color="#30423E",
    )
    fig.text(
        0.10,
        0.065,
        "Mean-score ensemble of CNN seeds 42, 1 and 2 on frozen Test sets. "
        "Random baselines: AUROC = 0.5; AUPRC = 0.496 for E. coli and 0.516 for B. subtilis.",
        ha="left",
        fontsize=base_font - 2.0,
        color="#4D5956",
    )
    stem = output_dir / f"cnn_within_cross_performance_matrix_{profile}"
    outputs = []
    for suffix, dpi in (("svg", 300), ("pdf", 300), ("png", 300), ("tiff", 600)):
        path = stem.with_suffix(f".{suffix}")
        kwargs = {"pil_kwargs": {"compression": "tiff_lzw"}} if suffix == "tiff" else {}
        fig.savefig(path, dpi=dpi, facecolor="white", **kwargs)
        outputs.append(str(path))
    plt.close(fig)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--final-outdir", required=True, type=Path)
    args = parser.parse_args()
    workdir = args.workdir.resolve()
    final_outdir = args.final_outdir.resolve()
    if workdir.parent != OUTROOT.parent.resolve() or final_outdir.parent != OUTROOT.parent.resolve():
        raise RuntimeError("Output leaves approved cross-species result root")
    if final_outdir != OUTROOT.resolve():
        raise RuntimeError("Unexpected final output directory")
    if not workdir.name.startswith(final_outdir.name + ".work_"):
        raise RuntimeError("Unexpected work directory name")
    if workdir.exists() or final_outdir.exists():
        raise FileExistsError("Refusing to overwrite work/final output")
    workdir.mkdir(parents=True)

    frames = {
        ("ecoli", "ecoli"): load_within("ecoli"),
        ("bsubtilis", "bsubtilis"): load_within("bsubtilis"),
    }
    frames.update(load_cross())
    for test_species in ("ecoli", "bsubtilis"):
        within = frames[(test_species, test_species)].sort_values("window_id").reset_index(drop=True)
        cross_train = "bsubtilis" if test_species == "ecoli" else "ecoli"
        cross = frames[(cross_train, test_species)].sort_values("window_id").reset_index(drop=True)
        check_reference(within, cross, f"within/cross target {test_species}")

    metrics = pd.DataFrame([metric_record(frame) for frame in frames.values()])
    validate_formal_cross(metrics)

    boot_rows = []
    paired_rows = []
    for test_species in ("ecoli", "bsubtilis"):
        within = frames[(test_species, test_species)].sort_values("window_id").reset_index(drop=True)
        cross_train = "bsubtilis" if test_species == "ecoli" else "ecoli"
        cross = frames[(cross_train, test_species)].sort_values("window_id").reset_index(drop=True)
        indices = bootstrap_indices(within)
        y_all = within["y_true"].astype(np.int8).to_numpy()
        scores = {
            test_species: within["score"].astype(float).to_numpy(),
            cross_train: cross["score"].astype(float).to_numpy(),
        }
        for replicate, idx in enumerate(indices):
            y = y_all[idx]
            prevalence = float(np.mean(y == 1))
            current = {}
            for train_species in (test_species, cross_train):
                score = scores[train_species][idx]
                auprc = float(average_precision_score(y, score))
                current[train_species] = {
                    "auroc": float(roc_auc_score(y, score)),
                    "auprc": auprc,
                    "auprc_minus_prevalence": auprc - prevalence,
                }
                boot_rows.append(
                    {
                        "train_species": train_species,
                        "test_species": test_species,
                        "evaluation_type": "within_species" if train_species == test_species else "zero_shot_transfer",
                        "replicate": replicate,
                        "n": int(len(y)),
                        "prevalence": prevalence,
                        **current[train_species],
                    }
                )
            paired_rows.append(
                {
                    "test_species": test_species,
                    "transfer_train_species": cross_train,
                    "replicate": replicate,
                    "delta_auroc_transfer_minus_within": current[cross_train]["auroc"] - current[test_species]["auroc"],
                    "delta_auprc_transfer_minus_within": current[cross_train]["auprc"] - current[test_species]["auprc"],
                }
            )
    boot = pd.DataFrame(boot_rows)
    expected_boot = 4 * BOOTSTRAP_REPLICATES
    if len(boot) != expected_boot:
        raise RuntimeError(f"Expected {expected_boot} bootstrap rows, found {len(boot)}")
    boot_ci = ci_table(boot)
    paired = pd.DataFrame(paired_rows)
    paired_ci_rows = []
    for key, group in paired.groupby(["test_species", "transfer_train_species"], sort=False):
        for metric in ("delta_auroc_transfer_minus_within", "delta_auprc_transfer_minus_within"):
            values = group[metric].astype(float).to_numpy()
            paired_ci_rows.append(
                {
                    "test_species": key[0],
                    "transfer_train_species": key[1],
                    "metric": metric,
                    "point_delta": float(
                        metrics.loc[
                            (metrics["train_species"] == key[1]) & (metrics["test_species"] == key[0]),
                            "auroc" if "auroc" in metric else "auprc",
                        ].iloc[0]
                        - metrics.loc[
                            (metrics["train_species"] == key[0]) & (metrics["test_species"] == key[0]),
                            "auroc" if "auroc" in metric else "auprc",
                        ].iloc[0]
                    ),
                    "bootstrap_replicates": len(values),
                    "ci_lower_2.5pct": float(np.quantile(values, 0.025)),
                    "ci_upper_97.5pct": float(np.quantile(values, 0.975)),
                    "bootstrap_mean": float(np.mean(values)),
                    "bootstrap_sd": float(np.std(values, ddof=1)),
                }
            )
    paired_ci = pd.DataFrame(paired_ci_rows)

    outputs = []
    for profile in ("manuscript", "ppt"):
        outputs.extend(draw_matrix(metrics, workdir, profile))
    atomic_tsv(metrics.sort_values(["test_species", "train_species"]), workdir / "cnn_performance_matrix_metrics.tsv")
    atomic_tsv(boot, workdir / "block_bootstrap_replicates.tsv.gz")
    atomic_tsv(boot_ci, workdir / "block_bootstrap_ci.tsv")
    atomic_tsv(paired, workdir / "paired_transfer_minus_within_replicates.tsv.gz")
    atomic_tsv(paired_ci, workdir / "paired_transfer_minus_within_ci.tsv")
    inputs = [CROSS_PREDICTIONS, CROSS_METRICS] + [
        WITHIN_FILES[species][seed] for species in ("ecoli", "bsubtilis") for seed in SEEDS
    ]
    atomic_json(
        {
            "status": "complete",
            "analysis": "cnn_within_cross_matrix_mean_score_v1",
            "aggregation": "mean_score_seeds42_1_2",
            "seeds": list(SEEDS),
            "split": "frozen_test_block50kb_strict500",
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_unit": "target_genomic_block50kb",
            "inputs": [{"path": str(path), "sha256": sha256_file(path)} for path in inputs],
            "outputs": [Path(path).name for path in outputs],
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
        workdir / "run_manifest.json",
    )
    (workdir / "RESULT_COMPLETE").write_text("complete\n")
    os.replace(workdir, final_outdir)
    print(metrics.sort_values(["test_species", "train_species"]).to_string(index=False), flush=True)
    print(paired_ci.to_string(index=False), flush=True)
    print(f"RESULT_DONE\t{final_outdir}", flush=True)


if __name__ == "__main__":
    main()
