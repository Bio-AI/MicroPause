from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.font_manager import findfont


ROOT = (Path(__file__).resolve().parents[2] / '12_figure2_micropause_prediction')
INPUT = ROOT / "04_figure2b_test_evaluation" / "figure2b_test_metrics.tsv"
OUTPUT = ROOT / "90_manuscript_figures" / "Figure_2B_model_performance.pdf"

LR_COLOR = "#3C5488"       # NPG blue
MP_COLOR = "#E64B35"       # NPG red

SPECIES_ORDER = ["ecoli", "bsub"]
SPECIES_LABELS = {
    "ecoli": r"$\it{E.\ coli}$",
    "bsub": r"$\it{B.\ subtilis}$",
}
LENGTH_ORDER = [51, 101, 201]
METRIC_ORDER = ["AUPRC", "AUROC"]
MODEL_ORDER = ["LR", "MicroPause"]


def resolve_column(df, candidates):
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise RuntimeError(
        f"Cannot find any of columns {candidates}. "
        f"Available columns: {list(df.columns)}"
    )


def standardize_model(x):
    s = str(x).strip().lower()
    if s == "lr":
        return "LR"
    if s in {"micropause", "mp"}:
        return "MicroPause"
    raise RuntimeError(f"Unexpected model label: {x}")


def load_metrics(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Missing input file: {path}")

    df = pd.read_csv(path, sep="\t")

    species_col = resolve_column(df, ["species"])
    length_col = resolve_column(df, ["length_bp", "length", "effective_length_bp"])
    model_col = resolve_column(df, ["model"])
    seed_col = resolve_column(df, ["seed"])
    auprc_col = resolve_column(df, ["AUPRC", "test_AUPRC", "auprc", "test_auprc"])
    auroc_col = resolve_column(df, ["AUROC", "test_AUROC", "auroc", "test_auroc"])

    df = df[
        [species_col, length_col, model_col, seed_col, auprc_col, auroc_col]
    ].copy()

    df.columns = ["species", "length_bp", "model", "seed", "AUPRC", "AUROC"]

    df["species"] = df["species"].astype(str).str.strip().str.lower()
    df["length_bp"] = pd.to_numeric(df["length_bp"]).astype(int)
    df["model"] = df["model"].map(standardize_model)
    df["seed"] = df["seed"].astype(str).str.strip()
    df["AUPRC"] = pd.to_numeric(df["AUPRC"])
    df["AUROC"] = pd.to_numeric(df["AUROC"])

    return df


def summarize(df):
    rows = []

    for species in SPECIES_ORDER:
        for length in LENGTH_ORDER:
            for model in MODEL_ORDER:
                sub = df[
                    (df["species"] == species)
                    & (df["length_bp"] == length)
                    & (df["model"] == model)
                ].copy()

                if sub.empty:
                    raise RuntimeError(
                        f"Missing rows for species={species}, length={length}, model={model}"
                    )

                expected_n = 1 if model == "LR" else 3
                if len(sub) != expected_n:
                    raise RuntimeError(
                        f"Expected {expected_n} rows for species={species}, "
                        f"length={length}, model={model}; found {len(sub)}"
                    )

                for metric in METRIC_ORDER:
                    values = sub[metric].to_numpy(dtype=float)
                    mean = float(values.mean())
                    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0

                    rows.append(
                        {
                            "species": species,
                            "length_bp": length,
                            "model": model,
                            "metric": metric,
                            "mean": mean,
                            "sd": sd,
                            "n_runs": len(values),
                        }
                    )

    out = pd.DataFrame(rows)

    if len(out) != 24:
        raise RuntimeError(f"Expected 24 summary rows, found {len(out)}")

    return out


def plot(summary):
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "font.size": 10,
        "axes.titlesize": 12,
        "legend.fontsize": 11,
    })

    fig, axes = plt.subplots(
        2, 2,
        figsize=(8.4, 4.9),
        sharex=False,
        sharey=False,
    )

    x = np.arange(len(LENGTH_ORDER), dtype=float)
    width = 0.34

    for i, species in enumerate(SPECIES_ORDER):
        for j, metric in enumerate(METRIC_ORDER):
            ax = axes[i, j]

            lr = (
                summary[
                    (summary["species"] == species)
                    & (summary["metric"] == metric)
                    & (summary["model"] == "LR")
                ]
                .sort_values("length_bp")
                .reset_index(drop=True)
            )

            mp = (
                summary[
                    (summary["species"] == species)
                    & (summary["metric"] == metric)
                    & (summary["model"] == "MicroPause")
                ]
                .sort_values("length_bp")
                .reset_index(drop=True)
            )

            if lr["length_bp"].tolist() != LENGTH_ORDER:
                raise RuntimeError(f"LR lengths incorrect for {species} {metric}")
            if mp["length_bp"].tolist() != LENGTH_ORDER:
                raise RuntimeError(f"MicroPause lengths incorrect for {species} {metric}")

            ax.bar(
                x - width / 2,
                lr["mean"].to_numpy(),
                width=width,
                color=LR_COLOR,
                edgecolor=LR_COLOR,
                linewidth=0.8,
                label="LR" if (i == 0 and j == 0) else None,
                zorder=2,
            )

            ax.bar(
                x + width / 2,
                mp["mean"].to_numpy(),
                width=width,
                color=MP_COLOR,
                edgecolor=MP_COLOR,
                linewidth=0.8,
                yerr=mp["sd"].to_numpy(),
                capsize=2.5,
                error_kw={
                    "elinewidth": 0.8,
                    "capthick": 0.8,
                    "ecolor": "black",
                },
                label="MicroPause" if (i == 0 and j == 0) else None,
                zorder=2,
            )

            ax.set_xticks(x)
            ax.set_xticklabels([str(v) for v in LENGTH_ORDER])
            ax.set_ylim(0.0, 1.02)
            ax.set_yticks(np.linspace(0, 1.0, 6))

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            ax.grid(False)

            if i == 0:
                ax.set_title(metric, pad=10, fontweight="bold")

    fig.text(0.03, 0.72, SPECIES_LABELS["ecoli"],
             rotation=90, va="center", ha="center", fontsize=12)
    fig.text(0.03, 0.29, SPECIES_LABELS["bsub"],
             rotation=90, va="center", ha="center", fontsize=12)

    fig.supxlabel("Input sequence length (bp)", y=0.10, fontsize=11)

    legend_handles = [
        Patch(facecolor=LR_COLOR, edgecolor=LR_COLOR, label="LR"),
        Patch(facecolor=MP_COLOR, edgecolor=MP_COLOR, label="MicroPause"),
    ]

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=2,
        frameon=False,
        handlelength=1.4,
        columnspacing=2.0,
    )

    plt.subplots_adjust(
        left=0.10,
        right=0.98,
        top=0.88,
        bottom=0.20,
        wspace=0.28,
        hspace=0.42,
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    plt.close(fig)


def main():
    df = load_metrics(INPUT)
    summary = summarize(df)
    plot(summary)

    print("Figure 2B QC: PASS")
    print("Font:", findfont("DejaVu Sans"))
    print("Output:", OUTPUT)
    print("Size (bytes):", OUTPUT.stat().st_size)
    print("Models: 6 LR + 18 MicroPause")
    print("MicroPause: mean ± SD, n=3 seeds")


if __name__ == "__main__":
    main()
