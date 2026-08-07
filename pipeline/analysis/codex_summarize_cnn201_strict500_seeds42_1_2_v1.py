#!/usr/bin/env python3

import csv
import json
import math
import os
import statistics
from pathlib import Path


BASE = Path("/data/szhao_data/03_Bacterial")
SEEDS = (42, 1, 2)
OUTDIR = (
    BASE
    / "results/model_cnn/seqonly201_strict500_seeds42_1_2_summary_v1"
)
PER_SEED_TSV = OUTDIR / "per_seed_metrics.tsv"
SUMMARY_TSV = OUTDIR / "mean_sd_summary.tsv"
MANIFEST_JSON = OUTDIR / "summary_manifest.json"
COMPLETE_FLAG = OUTDIR / "SUMMARY_COMPLETE"


def read_tsv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def atomic_write_tsv(path, rows, fieldnames):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            delimiter="\t",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def atomic_write_json(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values)


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    per_seed = []
    source_files = {}

    for seed in SEEDS:
        result_dir = (
            BASE
            / f"results/model_cnn/seqonly201_strict500_seed{seed}_v1"
        )
        metrics_path = result_dir / "metrics.tsv"
        complete_path = result_dir / "TRAINING_COMPLETE"
        metadata_path = result_dir / "run_metadata.json"
        for required in (metrics_path, complete_path, metadata_path):
            if not required.is_file():
                raise FileNotFoundError(required)
        if complete_path.read_text().strip() != "complete":
            raise RuntimeError(f"Incomplete training flag for seed {seed}")

        rows = read_tsv(metrics_path)
        if {row["split"] for row in rows} != {"train", "val", "test"}:
            raise RuntimeError(f"Unexpected metrics splits for seed {seed}")
        with open(metadata_path) as handle:
            metadata = json.load(handle)
        if int(metadata["model_parameters"]["model_seed"]) != seed:
            raise RuntimeError(f"Metadata seed mismatch for seed {seed}")
        if metadata["split_counts"] != {
            "test": 10465,
            "train": 49065,
            "val": 10196,
        }:
            raise RuntimeError(f"Split counts changed for seed {seed}")

        source_files[str(seed)] = {
            "metrics": str(metrics_path),
            "metadata": str(metadata_path),
        }
        for row in rows:
            per_seed.append(
                {
                    "seed": seed,
                    "split": row["split"],
                    "n": int(row["n"]),
                    "positive": int(row["positive"]),
                    "negative": int(row["negative"]),
                    "auroc": float(row["auroc"]),
                    "auprc": float(row["auprc"]),
                    "accuracy_0.5": float(row["accuracy_0.5"]),
                    "f1_0.5": float(row["f1_0.5"]),
                }
            )

    summary = []
    metric_names = ("auroc", "auprc", "accuracy_0.5", "f1_0.5")
    for split_name in ("train", "val", "test"):
        split_rows = [
            row for row in per_seed if row["split"] == split_name
        ]
        for metric_name in metric_names:
            values = [float(row[metric_name]) for row in split_rows]
            mean_value, sd_value = mean_sd(values)
            summary.append(
                {
                    "split": split_name,
                    "metric": metric_name,
                    "n_seeds": len(values),
                    "mean": mean_value,
                    "sd": sd_value,
                    "min": min(values),
                    "max": max(values),
                    "values_seed42_1_2": ",".join(
                        f"{value:.10f}" for value in values
                    ),
                }
            )

    if any(not math.isfinite(float(row["mean"])) for row in summary):
        raise RuntimeError("Non-finite summary metric")

    atomic_write_tsv(
        PER_SEED_TSV,
        per_seed,
        [
            "seed",
            "split",
            "n",
            "positive",
            "negative",
            "auroc",
            "auprc",
            "accuracy_0.5",
            "f1_0.5",
        ],
    )
    atomic_write_tsv(
        SUMMARY_TSV,
        summary,
        [
            "split",
            "metric",
            "n_seeds",
            "mean",
            "sd",
            "min",
            "max",
            "values_seed42_1_2",
        ],
    )
    atomic_write_json(
        MANIFEST_JSON,
        {
            "seeds_in_report_order": list(SEEDS),
            "fixed_split_seed": 42,
            "strict_distance_bp": 500,
            "sequence_length": 201,
            "source_files": source_files,
            "per_seed_metrics": str(PER_SEED_TSV),
            "mean_sd_summary": str(SUMMARY_TSV),
            "sd_definition": "sample standard deviation, ddof=1",
        },
    )
    COMPLETE_FLAG.write_text("complete\n")

    print("CNN201_MULTISEED_SUMMARY_DONE", flush=True)
    for row in summary:
        if row["split"] in {"val", "test"} and row["metric"] in {
            "auroc",
            "auprc",
        }:
            print(
                f"SUMMARY\t{row['split']}\t{row['metric']}"
                f"\tmean={row['mean']:.6f}\tsd={row['sd']:.6f}"
                f"\tmin={row['min']:.6f}\tmax={row['max']:.6f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
