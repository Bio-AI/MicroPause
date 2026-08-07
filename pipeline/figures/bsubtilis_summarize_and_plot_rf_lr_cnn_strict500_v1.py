#!/usr/bin/env python3

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


BASE = Path("/data/szhao_data/03_Bacterial/species/bsubtilis")
CNN_SEEDS = (42, 1, 2)
EXPECTED_TEST_N = 6551
EXPECTED_TEST_POSITIVE = 3381
EXPECTED_TEST_NEGATIVE = 3170
EXPECTED_SPLIT_COUNTS = {"train": 31005, "val": 6594, "test": 6551}

MODEL_PATHS = {
    "LR": (
        BASE / "results/model_lr/full_feature_l2_strict500_seed42_v1",
        "lr_score",
    ),
    "RF": (
        BASE
        / "results/model_rf/full_feature_rf_v2_dnashape_strict500_seed42_v1",
        "rf_score",
    ),
    "CNN seed 42": (
        BASE / "results/model_cnn/seqonly201_strict500_seed42_v1",
        "cnn_score",
    ),
    "CNN seed 1": (
        BASE / "results/model_cnn/seqonly201_strict500_seed1_v1",
        "cnn_score",
    ),
    "CNN seed 2": (
        BASE / "results/model_cnn/seqonly201_strict500_seed2_v1",
        "cnn_score",
    ),
}

EXPECTED_PREDICTION_SHA256 = {
    "LR": "f8317290aa9630c83c1c88abfce966f4cbb88c32653480fe059d8375c1472ec6",
    "RF": "3327175a63e0f2c6c17ac1d6d23a2baa48cab4fe6209904977148f30a9adddb9",
    "CNN seed 42": "8ebd742b76ebe9ce771d3709fac9c3005d4e320d2e88df1c95b8e60f60ff7c32",
    "CNN seed 1": "cc36066f73b19f8a48724a1adab5e875e334cd8441ec070259f0ef597ec64e14",
    "CNN seed 2": "835e332fe1b4df47deefd930142e7265d167e720aa61817a939f86867b378099",
}

COLORS = {"LR": "#767676", "RF": "#3775BA", "CNN": "#B64342"}


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [
    "Arial",
    "DejaVu Sans",
    "Liberation Sans",
]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams.update(
    {
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.0,
        "axes.linewidth": 0.8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "legend.frameon": False,
    }
)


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


def read_test_predictions(name, result_dir, score_column):
    path = result_dir / "predictions_all_splits.tsv"
    metrics_path = result_dir / "metrics.tsv"
    for required in (path, metrics_path):
        if not required.is_file():
            raise FileNotFoundError(required)
        if required.is_symlink():
            raise RuntimeError(f"Refusing symlink input: {required}")
    observed_sha = sha256_file(path)
    if observed_sha != EXPECTED_PREDICTION_SHA256[name]:
        raise RuntimeError(f"Prediction SHA256 changed for {name}: {observed_sha}")

    frame = pd.read_csv(path, sep="\t")
    label_column = "y_true" if "y_true" in frame.columns else "y_binary"
    required_columns = {"window_id", "split", label_column, score_column}
    missing = sorted(required_columns - set(frame.columns))
    if missing:
        raise RuntimeError(f"Missing columns for {name}: {missing}")
    frame = frame.loc[
        frame["split"].astype(str) == "test",
        ["window_id", label_column, score_column],
    ].copy()
    frame = frame.rename(columns={label_column: "y_true", score_column: "score"})
    if len(frame) != EXPECTED_TEST_N:
        raise RuntimeError(f"Expected {EXPECTED_TEST_N} test rows for {name}")
    if frame["window_id"].duplicated().any():
        raise RuntimeError(f"Duplicate test window IDs for {name}")
    if frame["score"].isna().any() or not frame["score"].between(0, 1).all():
        raise RuntimeError(f"Invalid prediction scores for {name}")
    return frame.set_index("window_id").sort_index(), path, metrics_path


def calculate_metrics(y_true, score):
    predicted = (score >= 0.5).astype(np.int8)
    return {
        "auroc": float(roc_auc_score(y_true, score)),
        "auprc": float(average_precision_score(y_true, score)),
        "accuracy_0.5": float(accuracy_score(y_true, predicted)),
        "f1_0.5": float(f1_score(y_true, predicted)),
    }


def validate_metric_file(name, metrics_path, calculated):
    frame = pd.read_csv(metrics_path, sep="\t")
    test = frame.loc[frame["split"].astype(str) == "test"]
    if len(test) != 1 or int(test.iloc[0]["n"]) != EXPECTED_TEST_N:
        raise RuntimeError(f"Unexpected test metric row for {name}")
    required_metrics = {"auroc", "auprc"}
    if not required_metrics.issubset(frame.columns):
        raise RuntimeError(f"Required metric columns are missing for {name}")
    for metric, value in calculated.items():
        if metric not in frame.columns:
            continue
        if not np.isclose(float(test.iloc[0][metric]), value, rtol=0, atol=1e-12):
            raise RuntimeError(f"Recomputed {metric} differs for {name}")


def interpolate_roc(y_true, score, grid):
    fpr, tpr, _ = roc_curve(y_true, score)
    values = np.interp(grid, fpr, tpr)
    values[0] = 0.0
    values[-1] = 1.0
    return values


def interpolate_pr(y_true, score, grid):
    precision, recall, _ = precision_recall_curve(y_true, score)
    recall = recall[::-1]
    precision = precision[::-1]
    return np.interp(grid, recall, precision)


def panel_label(ax, label):
    ax.text(
        -0.17,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def draw_roc(ax, y_true, scores, metrics, show_panel_label=True):
    for name, key in (("L2 LR", "LR"), ("RF", "RF")):
        fpr, tpr, _ = roc_curve(y_true, scores[key])
        ax.plot(
            fpr,
            tpr,
            color=COLORS[key],
            linewidth=1.55,
            label=f"{name} ({metrics[key]['auroc']:.3f})",
        )
    grid = np.linspace(0.0, 1.0, 1001)
    cnn_curves = np.vstack(
        [interpolate_roc(y_true, scores[f"CNN seed {seed}"], grid) for seed in CNN_SEEDS]
    )
    cnn_mean = cnn_curves.mean(axis=0)
    cnn_sd = cnn_curves.std(axis=0, ddof=1)
    ax.fill_between(
        grid,
        np.clip(cnn_mean - cnn_sd, 0, 1),
        np.clip(cnn_mean + cnn_sd, 0, 1),
        color=COLORS["CNN"],
        alpha=0.14,
        linewidth=0,
    )
    for seed in CNN_SEEDS:
        ax.plot(
            grid,
            interpolate_roc(y_true, scores[f"CNN seed {seed}"], grid),
            color=COLORS["CNN"],
            linewidth=0.55,
            alpha=0.28,
        )
    cnn_auc = [metrics[f"CNN seed {seed}"]["auroc"] for seed in CNN_SEEDS]
    ax.plot(
        grid,
        cnn_mean,
        color=COLORS["CNN"],
        linewidth=1.8,
        label=f"CNN mean ({np.mean(cnn_auc):.3f} ± {np.std(cnn_auc, ddof=1):.3f})",
    )
    ax.plot([0, 1], [0, 1], "--", color="#A3A3A3", linewidth=0.8, label="Chance")
    ax.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        xlim=(0, 1),
        ylim=(0, 1.01),
        title="Test-set ROC",
    )
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.legend(loc="lower right", handlelength=2.1)
    if show_panel_label:
        panel_label(ax, "a")
    return pd.DataFrame(
        {
            "fpr": grid,
            "lr_tpr": interpolate_roc(y_true, scores["LR"], grid),
            "rf_tpr": interpolate_roc(y_true, scores["RF"], grid),
            "cnn_seed42_tpr": cnn_curves[0],
            "cnn_seed1_tpr": cnn_curves[1],
            "cnn_seed2_tpr": cnn_curves[2],
            "cnn_mean_tpr": cnn_mean,
            "cnn_sd_tpr": cnn_sd,
        }
    )


def draw_pr(ax, y_true, scores, metrics, show_panel_label=True):
    for name, key in (("L2 LR", "LR"), ("RF", "RF")):
        precision, recall, _ = precision_recall_curve(y_true, scores[key])
        ax.plot(
            recall,
            precision,
            color=COLORS[key],
            linewidth=1.55,
            label=f"{name} ({metrics[key]['auprc']:.3f})",
        )
    grid = np.linspace(0.0, 1.0, 1001)
    cnn_curves = np.vstack(
        [interpolate_pr(y_true, scores[f"CNN seed {seed}"], grid) for seed in CNN_SEEDS]
    )
    cnn_mean = cnn_curves.mean(axis=0)
    cnn_sd = cnn_curves.std(axis=0, ddof=1)
    ax.fill_between(
        grid,
        np.clip(cnn_mean - cnn_sd, 0, 1),
        np.clip(cnn_mean + cnn_sd, 0, 1),
        color=COLORS["CNN"],
        alpha=0.14,
        linewidth=0,
    )
    for seed in CNN_SEEDS:
        ax.plot(
            grid,
            interpolate_pr(y_true, scores[f"CNN seed {seed}"], grid),
            color=COLORS["CNN"],
            linewidth=0.55,
            alpha=0.28,
        )
    cnn_auprc = [metrics[f"CNN seed {seed}"]["auprc"] for seed in CNN_SEEDS]
    ax.plot(
        grid,
        cnn_mean,
        color=COLORS["CNN"],
        linewidth=1.8,
        label=f"CNN mean ({np.mean(cnn_auprc):.3f} ± {np.std(cnn_auprc, ddof=1):.3f})",
    )
    prevalence = float(np.mean(y_true))
    ax.axhline(
        prevalence,
        linestyle="--",
        color="#A3A3A3",
        linewidth=0.8,
        label=f"Baseline={prevalence:.3f}",
    )
    ax.set(
        xlabel="Recall",
        ylabel="Precision",
        xlim=(0, 1),
        ylim=(0, 1.01),
        title="Test-set precision–recall",
    )
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.legend(loc="lower left", handlelength=2.1)
    if show_panel_label:
        panel_label(ax, "b")
    return pd.DataFrame(
        {
            "recall": grid,
            "lr_precision": interpolate_pr(y_true, scores["LR"], grid),
            "rf_precision": interpolate_pr(y_true, scores["RF"], grid),
            "cnn_seed42_precision": cnn_curves[0],
            "cnn_seed1_precision": cnn_curves[1],
            "cnn_seed2_precision": cnn_curves[2],
            "cnn_mean_precision": cnn_mean,
            "cnn_sd_precision": cnn_sd,
        }
    )


def draw_performance(ax, metrics, show_panel_label=True):
    metric_names = ("AUROC", "AUPRC")
    metric_keys = ("auroc", "auprc")
    x = np.arange(2, dtype=float)
    offsets = {"LR": -0.22, "RF": 0.0, "CNN": 0.22}
    markers = {"LR": "D", "RF": "s", "CNN": "o"}

    for model in ("LR", "RF"):
        values = np.array([metrics[model][key] for key in metric_keys])
        ax.scatter(
            x + offsets[model],
            values,
            s=28,
            marker=markers[model],
            color=COLORS[model],
            edgecolor="white",
            linewidth=0.5,
            label="L2 LR" if model == "LR" else "RF",
            zorder=4,
        )
    cnn_values = np.array(
        [[metrics[f"CNN seed {seed}"][key] for key in metric_keys] for seed in CNN_SEEDS]
    )
    cnn_mean = cnn_values.mean(axis=0)
    cnn_sd = cnn_values.std(axis=0, ddof=1)
    ax.errorbar(
        x + offsets["CNN"],
        cnn_mean,
        yerr=cnn_sd,
        fmt="o",
        color=COLORS["CNN"],
        ecolor=COLORS["CNN"],
        elinewidth=1.1,
        capsize=2.5,
        markersize=5.5,
        markeredgecolor="white",
        markeredgewidth=0.5,
        label="CNN mean ± SD",
        zorder=5,
    )
    seed_offsets = np.array([-0.035, 0.0, 0.035])
    for seed_index, seed in enumerate(CNN_SEEDS):
        ax.scatter(
            x + offsets["CNN"] + seed_offsets[seed_index],
            cnn_values[seed_index],
            s=11,
            color="#E9A6A1",
            edgecolor=COLORS["CNN"],
            linewidth=0.45,
            zorder=4,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0.80, 0.90)
    ax.set_yticks(np.arange(0.80, 0.901, 0.02))
    ax.set_ylabel("Test performance")
    ax.set_title("Model comparison")
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.55, zorder=0)
    ax.legend(loc="lower right", handletextpad=0.5)
    if show_panel_label:
        panel_label(ax, "c")


def save_figure(fig, output_base):
    fig.savefig(output_base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(
        output_base.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    fig.savefig(
        output_base.with_suffix(".png"),
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def summarize_cnn_metrics(metrics, summary_work, summary_final):
    rows = []
    for seed in CNN_SEEDS:
        name = f"CNN seed {seed}"
        result_dir = MODEL_PATHS[name][0]
        metrics_frame = pd.read_csv(result_dir / "metrics.tsv", sep="\t")
        metadata_path = result_dir / "run_metadata.json"
        complete_path = result_dir / "TRAINING_COMPLETE"
        if not metadata_path.is_file() or not complete_path.is_file():
            raise FileNotFoundError(result_dir)
        if complete_path.read_text().strip() != "complete":
            raise RuntimeError(f"Incomplete CNN training flag for seed {seed}")
        with open(metadata_path) as handle:
            metadata = json.load(handle)
        if int(metadata["model_parameters"]["model_seed"]) != seed:
            raise RuntimeError(f"CNN metadata seed mismatch for seed {seed}")
        if int(metadata["model_parameters"]["split_seed"]) != 42:
            raise RuntimeError(f"CNN split seed mismatch for seed {seed}")
        if metadata["split_counts"] != {
            "test": 6551,
            "train": 31005,
            "val": 6594,
        }:
            raise RuntimeError(f"CNN split counts changed for seed {seed}")
        if metadata["test_used_for_training_or_early_stopping"] is not False:
            raise RuntimeError(f"Test isolation failed for seed {seed}")
        for _, row in metrics_frame.iterrows():
            rows.append(
                {
                    "seed": seed,
                    "split": str(row["split"]),
                    "n": int(row["n"]),
                    "positive": int(row["positive"]),
                    "negative": int(row["negative"]),
                    "auroc": float(row["auroc"]),
                    "auprc": float(row["auprc"]),
                    "accuracy_0.5": float(row["accuracy_0.5"]),
                    "f1_0.5": float(row["f1_0.5"]),
                }
            )
    per_seed = pd.DataFrame(rows)
    summary_rows = []
    for split_name in ("train", "val", "test"):
        split_rows = per_seed.loc[per_seed["split"] == split_name]
        for metric_name in ("auroc", "auprc", "accuracy_0.5", "f1_0.5"):
            values = split_rows[metric_name].astype(float).to_numpy()
            summary_rows.append(
                {
                    "split": split_name,
                    "metric": metric_name,
                    "n_seeds": len(values),
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                    "values_seed42_1_2": ",".join(f"{value:.10f}" for value in values),
                }
            )
    summary = pd.DataFrame(summary_rows)
    if not np.isfinite(summary[["mean", "sd", "min", "max"]].to_numpy()).all():
        raise RuntimeError("Non-finite CNN summary value")
    atomic_tsv(per_seed, summary_work / "per_seed_metrics.tsv")
    atomic_tsv(summary, summary_work / "mean_sd_summary.tsv")
    manifest = {
        "status": "PASS",
        "species": "Bacillus subtilis 168",
        "seeds_in_report_order": list(CNN_SEEDS),
        "fixed_split_seed": 42,
        "strict_distance_bp": 500,
        "sequence_length": 201,
        "sd_definition": "sample standard deviation, ddof=1",
        "per_seed_metrics": str(summary_final / "per_seed_metrics.tsv"),
        "mean_sd_summary": str(summary_final / "mean_sd_summary.tsv"),
        "source_metrics": {
            str(seed): str(MODEL_PATHS[f"CNN seed {seed}"][0] / "metrics.tsv")
            for seed in CNN_SEEDS
        },
    }
    atomic_json(manifest, summary_work / "summary_manifest.json")
    (summary_work / "SUMMARY_COMPLETE").write_text("complete\n")
    return per_seed, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-work", type=Path, required=True)
    parser.add_argument("--summary-final", type=Path, required=True)
    parser.add_argument("--figure-work", type=Path, required=True)
    parser.add_argument("--figure-final", type=Path, required=True)
    args = parser.parse_args()

    expected_summary_parent = BASE / "results/model_cnn"
    expected_figure_parent = BASE / "results/model_comparison"
    summary_work = args.summary_work.resolve()
    summary_final = args.summary_final.resolve()
    figure_work = args.figure_work.resolve()
    figure_final = args.figure_final.resolve()
    if summary_work.parent != expected_summary_parent or summary_final.parent != expected_summary_parent:
        raise RuntimeError("Summary output is outside the approved model_cnn root")
    if figure_work.parent != expected_figure_parent or figure_final.parent != expected_figure_parent:
        raise RuntimeError("Figure output is outside the approved model_comparison root")
    if summary_final.name != "seqonly201_strict500_seeds42_1_2_summary_v1":
        raise RuntimeError("Unexpected summary directory name")
    if figure_final.name != "rf_lr_cnn_strict500_seed42_cnn3seeds_v1":
        raise RuntimeError("Unexpected figure directory name")
    if not summary_work.name.startswith(summary_final.name + ".work_"):
        raise RuntimeError("Unexpected summary work-directory name")
    if not figure_work.name.startswith(figure_final.name + ".work_"):
        raise RuntimeError("Unexpected figure work-directory name")
    for path in (summary_work, summary_final, figure_work, figure_final):
        if path.exists():
            raise FileExistsError(path)
    summary_work.mkdir(parents=True)
    figure_work.mkdir(parents=True)

    per_seed, summary = summarize_cnn_metrics(metrics=None, summary_work=summary_work, summary_final=summary_final)

    frames = {}
    source_paths = {}
    metric_paths = {}
    for name, (result_dir, score_column) in MODEL_PATHS.items():
        frame, prediction_path, metrics_path = read_test_predictions(
            name, result_dir, score_column
        )
        frames[name] = frame
        source_paths[name] = prediction_path
        metric_paths[name] = metrics_path
    reference = frames["RF"]
    for name, frame in frames.items():
        if not reference.index.equals(frame.index):
            raise RuntimeError(f"Test window IDs differ for {name}")
        if not np.array_equal(
            reference["y_true"].astype(int).to_numpy(),
            frame["y_true"].astype(int).to_numpy(),
        ):
            raise RuntimeError(f"Test labels differ for {name}")

    y_true = reference["y_true"].astype(int).to_numpy()
    if int(y_true.sum()) != EXPECTED_TEST_POSITIVE:
        raise RuntimeError("Unexpected positive test count")
    if int((y_true == 0).sum()) != EXPECTED_TEST_NEGATIVE:
        raise RuntimeError("Unexpected negative test count")
    scores = {name: frame["score"].astype(float).to_numpy() for name, frame in frames.items()}
    calculated_metrics = {name: calculate_metrics(y_true, score) for name, score in scores.items()}
    for name, metrics_path in metric_paths.items():
        validate_metric_file(name, metrics_path, calculated_metrics[name])

    aligned = pd.DataFrame(
        {
            "window_id": reference.index,
            "y_true": y_true,
            "lr_score": scores["LR"],
            "rf_score": scores["RF"],
            "cnn_seed42_score": scores["CNN seed 42"],
            "cnn_seed1_score": scores["CNN seed 1"],
            "cnn_seed2_score": scores["CNN seed 2"],
        }
    )
    aligned["cnn_score_mean"] = aligned[
        ["cnn_seed42_score", "cnn_seed1_score", "cnn_seed2_score"]
    ].mean(axis=1)
    atomic_tsv(aligned, figure_work / "source_data_test_predictions.tsv")

    metric_rows = []
    for name in ("LR", "RF", "CNN seed 42", "CNN seed 1", "CNN seed 2"):
        seed = 42 if name in {"LR", "RF", "CNN seed 42"} else int(name.rsplit(" ", 1)[1])
        metric_rows.append(
            {
                "model": name,
                "model_seed": seed,
                "split_seed": 42,
                "n": EXPECTED_TEST_N,
                "positive": EXPECTED_TEST_POSITIVE,
                "negative": EXPECTED_TEST_NEGATIVE,
                **calculated_metrics[name],
            }
        )
    atomic_tsv(pd.DataFrame(metric_rows), figure_work / "source_data_test_metrics.tsv")

    cnn_test_summary = summary.loc[summary["split"] == "test"].copy()
    comparison_rows = []
    for metric_key in ("auroc", "auprc", "accuracy_0.5", "f1_0.5"):
        for model in ("LR", "RF"):
            comparison_rows.append(
                {
                    "model": model,
                    "metric": metric_key,
                    "n_model_seeds": 1,
                    "mean": calculated_metrics[model][metric_key],
                    "sd": np.nan,
                    "variability": "not applicable; one prespecified seed",
                }
            )
        row = cnn_test_summary.loc[cnn_test_summary["metric"] == metric_key].iloc[0]
        comparison_rows.append(
            {
                "model": "CNN",
                "metric": metric_key,
                "n_model_seeds": 3,
                "mean": float(row["mean"]),
                "sd": float(row["sd"]),
                "variability": "sample standard deviation across model seeds 42, 1, 2",
            }
        )
    atomic_tsv(pd.DataFrame(comparison_rows), figure_work / "source_data_model_comparison.tsv")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65))
    roc_data = draw_roc(axes[0], y_true, scores, calculated_metrics)
    pr_data = draw_pr(axes[1], y_true, scores, calculated_metrics)
    draw_performance(axes[2], calculated_metrics)
    fig.tight_layout(w_pad=1.7)
    save_figure(
        fig,
        figure_work / "bsubtilis_strict500_test_roc_pr_performance_comparison_v1",
    )

    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    draw_roc(ax, y_true, scores, calculated_metrics, show_panel_label=False)
    fig.tight_layout()
    save_figure(fig, figure_work / "bsubtilis_strict500_test_roc_v1")

    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    draw_pr(ax, y_true, scores, calculated_metrics, show_panel_label=False)
    fig.tight_layout()
    save_figure(fig, figure_work / "bsubtilis_strict500_test_pr_v1")

    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    draw_performance(ax, calculated_metrics, show_panel_label=False)
    fig.tight_layout()
    save_figure(fig, figure_work / "bsubtilis_strict500_test_performance_v1")

    atomic_tsv(roc_data, figure_work / "source_data_roc_curves.tsv")
    atomic_tsv(pr_data, figure_work / "source_data_pr_curves.tsv")

    figure_manifest = {
        "status": "PASS",
        "species": "Bacillus subtilis 168",
        "core_conclusion": "CNN outperforms RF and L2 LR on the held-out strict500 test set and is stable across model seeds 42, 1, and 2.",
        "figure_archetype": "quantitative grid",
        "backend": "Python matplotlib",
        "test_n": EXPECTED_TEST_N,
        "test_positive": EXPECTED_TEST_POSITIVE,
        "test_negative": EXPECTED_TEST_NEGATIVE,
        "fixed_split_seed": 42,
        "cnn_model_seeds": list(CNN_SEEDS),
        "cnn_variability": "sample standard deviation across model seeds, ddof=1",
        "roc_pr_cnn_curve": "pointwise mean and sample SD of three seed-specific curves on a 1001-point common grid",
        "test_used_for_model_selection": False,
        "prediction_inputs": {
            name: {"path": str(path), "sha256": EXPECTED_PREDICTION_SHA256[name]}
            for name, path in source_paths.items()
        },
        "summary_directory": str(summary_final),
        "output_directory": str(figure_final),
        "export_formats": ["svg", "pdf", "tiff_600dpi_lzw", "png_300dpi"],
    }
    atomic_json(figure_manifest, figure_work / "figure_manifest.json")

    qa_text = """Core conclusion: CNN outperforms RF and L2 LR on the held-out strict500 test set and is stable across three model seeds.
Archetype: quantitative grid.
Backend: Python/matplotlib only.
Final size: 7.2 inches wide (approximately 183 mm), double-column.
Test set: n=6551; positive=3381; negative=3170; fixed block50kb split seed=42; strict500.
Variability: CNN error bars and bands are sample SD across model seeds 42, 1, and 2 (ddof=1). RF and LR use one prespecified seed and therefore have no error bars.
Model selection: validation AUROC selected CNN checkpoints; the test set was not used for training, early stopping, or seed selection.
Traceability: aligned predictions, metrics, ROC curves, and PR curves are provided as TSV source data.
Editable text: SVG fonttype=none; PDF fonttype=42.
Color/accessibility: LR gray, RF blue, CNN red; marker shapes distinguish methods in the performance panel.
Integrity: no raster image manipulation; figures are direct renders of frozen prediction tables.
"""
    (figure_work / "figure_qa.txt").write_text(qa_text)
    (figure_work / "FIGURE_COMPLETE").write_text("complete\n")

    required_figure_outputs = [
        figure_work / f"bsubtilis_strict500_test_{stem}_v1.{extension}"
        for stem in ("roc_pr_performance_comparison", "roc", "pr", "performance")
        for extension in ("svg", "pdf", "tiff", "png")
    ]
    for path in required_figure_outputs:
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty figure output: {path}")
    combined_svg = figure_work / "bsubtilis_strict500_test_roc_pr_performance_comparison_v1.svg"
    if "<text" not in combined_svg.read_text():
        raise RuntimeError("Combined SVG does not contain editable text nodes")

    if summary_final.exists() or figure_final.exists():
        raise FileExistsError("Final output appeared during generation")
    os.replace(summary_work, summary_final)
    os.replace(figure_work, figure_final)

    print("BSUB_CNN_MULTISEED_SUMMARY_AND_MODEL_FIGURES_DONE", flush=True)
    print(f"summary_dir\t{summary_final}", flush=True)
    print(f"figure_dir\t{figure_final}", flush=True)
    for row in comparison_rows:
        if row["metric"] in {"auroc", "auprc"}:
            print(
                f"COMPARE\t{row['model']}\t{row['metric']}\tmean={row['mean']:.6f}"
                + (f"\tsd={row['sd']:.6f}" if math.isfinite(float(row["sd"])) else ""),
                flush=True,
            )


if __name__ == "__main__":
    main()
