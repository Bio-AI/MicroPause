#!/usr/bin/env python3
"""Create publication-grade validation and test TF-MoDISco logos."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import h5py
import logomaker
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


ALLOWED_ROOT = Path("/data/szhao_data/03_Bacterial/species/bsubtilis")
EXPECTED_H5_HASHES = {
    "validation": "b00b45d6388eb845d1bff908ac0e44e9e2be7a8bdbfd09d2b3cd7c08df9f432d",
    "test": "c6c5db920c09d7bbb27e5a2dd0563c9c9a6bda2c76923bfdb3801c899bb041cd",
}
EXPECTED_PATTERN_COUNTS = {"validation": 11, "test": 7}
COLORS = {"A": "#2E8B57", "C": "#377EB8", "G": "#E69F00", "T": "#D55E5E"}
BASES = ["A", "C", "G", "T"]


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-dir", required=True, type=Path)
    parser.add_argument("--test-dir", required=True, type=Path)
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--final-outdir", required=True, type=Path)
    parser.add_argument("--slurm-job-id", required=True)
    return parser.parse_args()


def ensure_within(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    root = ALLOWED_ROOT.resolve(strict=True)
    if resolved != root and root not in resolved.parents:
        raise SystemExit(f"Refusing out-of-scope path: {resolved}")
    return resolved


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def numeric_pattern_sort(name: str) -> int:
    return int(name.rsplit("_", 1)[1])


def information_matrix(probability: np.ndarray) -> np.ndarray:
    probability = np.asarray(probability, dtype=float)
    probability = probability / probability.sum(axis=1, keepdims=True)
    safe = np.clip(probability, 1e-12, 1.0)
    information_per_position = 2.0 + np.sum(safe * np.log2(safe), axis=1)
    return probability * information_per_position[:, None]


def load_patterns(role: str, h5_path: Path) -> list[dict]:
    patterns = []
    with h5py.File(h5_path, "r") as handle:
        if int(handle.attrs["window_size"]) != 201:
            raise SystemExit(f"Unexpected saved window size in {h5_path}")
        if sorted(handle.keys()) != ["pos_patterns"]:
            raise SystemExit(f"Unexpected top-level groups in {h5_path}")
        names = sorted(handle["pos_patterns"].keys(), key=numeric_pattern_sort)
        if len(names) != EXPECTED_PATTERN_COUNTS[role]:
            raise SystemExit(f"Unexpected {role} pattern count: {len(names)}")
        for name in names:
            pattern = handle["pos_patterns"][name]
            probability = pattern["sequence"][...].astype(float)
            contribution = pattern["contrib_scores"][...].astype(float)
            seqlets = pattern["seqlets"]
            starts = seqlets["start"][...].astype(int)
            ends = seqlets["end"][...].astype(int)
            revcomp = seqlets["is_revcomp"][...].astype(bool)
            n_seqlets = int(np.ravel(seqlets["n_seqlets"][...])[0])
            if not (
                probability.shape == contribution.shape
                and probability.shape[1] == 4
                and probability.shape[0] == 50
                and np.isfinite(probability).all()
                and np.isfinite(contribution).all()
                and np.all(probability >= 0)
                and n_seqlets == len(starts) == len(ends) == len(revcomp)
            ):
                raise SystemExit(f"Pattern QC failed for {role} {name}")
            median_start = int(np.rint(np.median(starts)))
            relative_positions = median_start + np.arange(probability.shape[0]) - 100
            midpoint_relative = (starts + ends) / 2.0 - 100.0
            absolute_profile = np.abs(contribution).sum(axis=1)
            informative = np.flatnonzero(
                absolute_profile >= 0.30 * absolute_profile.max()
            )
            if len(informative) == 0:
                raise SystemExit(f"No informative core for {role} {name}")
            consensus = "".join(np.array(BASES)[np.argmax(probability, axis=1)])
            core_start_index = int(informative[0])
            core_end_index = int(informative[-1])
            patterns.append(
                {
                    "role": role,
                    "name": name,
                    "probability": probability,
                    "information": information_matrix(probability),
                    "contribution": contribution,
                    "n_seqlets": n_seqlets,
                    "relative_positions": relative_positions,
                    "median_midpoint": float(np.median(midpoint_relative)),
                    "revcomp_fraction": float(revcomp.mean()),
                    "core_start_relative": int(relative_positions[core_start_index]),
                    "core_end_relative": int(relative_positions[core_end_index]),
                    "core_consensus": consensus[
                        core_start_index : core_end_index + 1
                    ],
                    "consensus_50bp": consensus,
                }
            )
    return patterns


def draw_logo(
    ax: plt.Axes,
    matrix: np.ndarray,
    x_values: np.ndarray,
    ylabel: str,
    ylim: tuple[float, float],
    global_xlim: tuple[float, float],
) -> None:
    frame = pd.DataFrame(matrix, columns=BASES, index=x_values)
    logomaker.Logo(
        frame,
        ax=ax,
        color_scheme=COLORS,
        stack_order="big_on_top",
        fade_probabilities=False,
    )
    ax.axvline(0, color="#222222", linestyle=(0, (3, 2)), linewidth=0.8, zorder=0)
    ax.axhline(0, color="#777777", linewidth=0.5, zorder=0)
    ax.set_xlim(*global_xlim)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_xticks(
        [x for x in [-30, -20, -10, 0, 10, 20, 30] if global_xlim[0] <= x <= global_xlim[1]]
    )
    ax.tick_params(length=2.5, width=0.6)


def save_bundle(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )


def plot_individual(
    item: dict,
    out_dir: Path,
    contrib_ylim: tuple[float, float],
    global_xlim: tuple[float, float],
) -> None:
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(7.2, 3.1),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.15], "hspace": 0.15},
    )
    draw_logo(
        axes[0], item["information"], item["relative_positions"], "Sequence (bits)", (0, 2.05), global_xlim
    )
    draw_logo(
        axes[1], item["contribution"], item["relative_positions"], "Contribution", contrib_ylim, global_xlim
    )
    axes[1].set_xlabel("Position relative to pause center (bp)")
    role_label = "Validation" if item["role"] == "validation" else "Test"
    fig.suptitle(
        f"{role_label} {item['name']} | n={item['n_seqlets']} seqlets | median midpoint={item['median_midpoint']:+.0f} bp",
        x=0.08,
        y=0.985,
        ha="left",
        fontsize=9,
        fontweight="bold",
    )
    fig.text(
        0.99,
        0.985,
        "Dashed line: pause center",
        ha="right",
        va="top",
        fontsize=6.5,
        color="#555555",
    )
    save_bundle(fig, out_dir / f"{item['name']}_sequence_contribution_logo")
    plt.close(fig)


def plot_overview(
    role: str,
    patterns: list[dict],
    out_dir: Path,
    contrib_ylim: tuple[float, float],
    global_xlim: tuple[float, float],
) -> None:
    n_patterns = len(patterns)
    height = 1.55 * n_patterns + 1.0
    fig, axes = plt.subplots(
        n_patterns,
        2,
        figsize=(7.2, height),
        squeeze=False,
        gridspec_kw={"hspace": 0.76, "wspace": 0.22},
    )
    for row, item in enumerate(patterns):
        draw_logo(
            axes[row, 0], item["information"], item["relative_positions"], "Bits", (0, 2.05), global_xlim
        )
        draw_logo(
            axes[row, 1], item["contribution"], item["relative_positions"], "Contribution", contrib_ylim, global_xlim
        )
        axes[row, 0].set_title(
            f"{item['name']} | n={item['n_seqlets']} | median={item['median_midpoint']:+.0f} bp",
            loc="left",
            fontsize=7.5,
            fontweight="bold",
            pad=2,
        )
        if row == 0:
            axes[row, 0].text(
                0.5, 1.23, "Sequence logo", transform=axes[row, 0].transAxes,
                ha="center", va="bottom", fontsize=9, fontweight="bold"
            )
            axes[row, 1].text(
                0.5, 1.23, "CNN contribution logo", transform=axes[row, 1].transAxes,
                ha="center", va="bottom", fontsize=9, fontweight="bold"
            )
        if row == n_patterns - 1:
            axes[row, 0].set_xlabel("Position relative to pause center (bp)")
            axes[row, 1].set_xlabel("Position relative to pause center (bp)")
    role_label = "Validation" if role == "validation" else "Independent test"
    n_examples = 3226 if role == "validation" else 3381
    fig.suptitle(
        f"B. subtilis {role_label} TF-MoDISco patterns",
        x=0.08,
        y=0.998,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    fig.text(
        0.08,
        0.988,
        f"Pause-centered sequence and CNN contribution signals | n={n_examples:,} positive windows | dashed line=pause center",
        ha="left",
        va="top",
        fontsize=7,
        color="#555555",
    )
    save_bundle(fig, out_dir / f"{role}_{n_patterns}patterns_logo_overview")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    validation_dir = ensure_within(args.validation_dir)
    test_dir = ensure_within(args.test_dir)
    workdir = ensure_within(args.workdir)
    final_outdir = ensure_within(args.final_outdir)
    if validation_dir.is_symlink() or test_dir.is_symlink():
        raise SystemExit("Refusing symlink TF-MoDISco input directory")
    if final_outdir.exists() or final_outdir.is_symlink():
        raise SystemExit(f"Final output already exists: {final_outdir}")
    if workdir.exists() or workdir.is_symlink():
        raise SystemExit(f"Work directory already exists: {workdir}")
    if (validation_dir / "TFMODISCO_VALIDATION_DISCOVERY_COMPLETE").read_text(encoding="utf-8").strip() != "PASS":
        raise SystemExit("Validation TF-MoDISco completion marker is not PASS")
    if (test_dir / "TFMODISCO_TEST_CONFIRMATION_COMPLETE").read_text(encoding="utf-8").strip() != "PASS":
        raise SystemExit("Test TF-MoDISco completion marker is not PASS")

    h5_paths = {
        "validation": validation_dir / "validation_discovery_modisco_results.h5",
        "test": test_dir / "test_confirmation_modisco_results.h5",
    }
    observed_hashes = {role: sha256(path) for role, path in h5_paths.items()}
    if observed_hashes != EXPECTED_H5_HASHES:
        raise SystemExit(
            f"HDF5 input hash mismatch: expected {EXPECTED_H5_HASHES}, got {observed_hashes}"
        )

    workdir.mkdir(parents=False, exist_ok=False)
    (workdir / "validation").mkdir()
    (workdir / "test").mkdir()
    role_patterns = {
        role: load_patterns(role, path) for role, path in h5_paths.items()
    }
    all_patterns = role_patterns["validation"] + role_patterns["test"]
    contrib_min = min(float(item["contribution"].min()) for item in all_patterns)
    contrib_max = max(float(item["contribution"].max()) for item in all_patterns)
    contrib_ylim = (min(-0.05, contrib_min * 1.10), max(0.05, contrib_max * 1.10))
    x_min = min(int(item["relative_positions"][0]) for item in all_patterns)
    x_max = max(int(item["relative_positions"][-1]) for item in all_patterns)
    global_xlim = (x_min - 0.7, x_max + 0.7)

    summary_rows = []
    for role, patterns in role_patterns.items():
        for item in patterns:
            plot_individual(item, workdir / role, contrib_ylim, global_xlim)
            summary_rows.append(
                {
                    "role": role,
                    "pattern": item["name"],
                    "n_seqlets": item["n_seqlets"],
                    "median_seqlet_midpoint_relative_to_pause": item["median_midpoint"],
                    "reverse_complement_fraction": item["revcomp_fraction"],
                    "informative_core_start_relative_to_pause": item["core_start_relative"],
                    "informative_core_end_relative_to_pause": item["core_end_relative"],
                    "informative_core_consensus": item["core_consensus"],
                    "consensus_50bp": item["consensus_50bp"],
                    "core_definition": "first-to-last position with absolute CWM >=30% of pattern maximum",
                }
            )
        plot_overview(role, patterns, workdir, contrib_ylim, global_xlim)

    summary_table = pd.DataFrame(summary_rows)
    summary_table.to_csv(workdir / "pattern_logo_source_data.tsv", sep="\t", index=False)
    contract = {
        "status": "pass",
        "core_conclusion": (
            "Validation and independent-test TF-MoDISco patterns display pause-centered sequence preferences and signed CNN contribution signals."
        ),
        "evidence_chain": {
            "validation_overview": "11 discovery patterns",
            "test_overview": "7 independently discovered confirmation patterns",
            "individual_logos": "full-resolution inspection of each sequence and contribution profile",
        },
        "archetype": "quantitative grid",
        "backend": "Python matplotlib and logomaker",
        "slurm_job_id": args.slurm_job_id,
        "source_h5_sha256": observed_hashes,
        "validation_patterns": 11,
        "test_patterns": 7,
        "sequence_logo": "information-content logo in bits from the TF-MoDISco PFM",
        "contribution_logo": "signed TF-MoDISco contribution-weight matrix",
        "displayed_window": "full stored 50 bp pattern without subjective trimming",
        "pause_coordinate": "pattern positions mapped by median aligned seqlet start; dashed line is pause center 0",
        "common_contribution_ylim_across_all_18_patterns": list(contrib_ylim),
        "common_x_limits_across_all_18_patterns": list(global_xlim),
        "exports": ["PNG 300 dpi", "SVG editable text", "PDF editable text", "TIFF 600 dpi LZW"],
        "review_risks_checked": [
            "input HDF5 hashes locked",
            "all matrices finite and 50 by 4",
            "signed negative contributions retained",
            "common x and contribution y scales used",
            "reverse-complement fractions reported",
        ],
    }
    (workdir / "figure_contract_and_qc.json").write_text(
        json.dumps(contract, indent=2) + "\n", encoding="utf-8"
    )

    expected_individuals = 18 * 4
    individual_files = list((workdir / "validation").glob("*")) + list((workdir / "test").glob("*"))
    if len(individual_files) != expected_individuals:
        raise SystemExit(
            f"Unexpected individual logo file count: {len(individual_files)}"
        )
    overview_files = list(workdir.glob("*_logo_overview.*"))
    if len(overview_files) != 8:
        raise SystemExit(f"Unexpected overview file count: {len(overview_files)}")
    for role, n_patterns in EXPECTED_PATTERN_COUNTS.items():
        png = workdir / f"{role}_{n_patterns}patterns_logo_overview.png"
        tiff = workdir / f"{role}_{n_patterns}patterns_logo_overview.tiff"
        for image_path in (png, tiff):
            with Image.open(image_path) as image:
                image.verify()

    output_hashes = {}
    for path in sorted(workdir.rglob("*")):
        if path.is_file():
            output_hashes[str(path.relative_to(workdir))] = sha256(path)
    manifest = {
        "status": "pass",
        "species": "Bacillus subtilis 168",
        "input_h5_sha256": observed_hashes,
        "output_sha256_before_manifest_and_marker": output_hashes,
    }
    (workdir / "pattern_logo_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (workdir / "PATTERN_LOGOS_COMPLETE").write_text("PASS\n", encoding="utf-8")
    os.replace(workdir, final_outdir)
    print(json.dumps(contract, indent=2), flush=True)
    print("BSUB_TFMODISCO_PATTERN_LOGOS_DONE", flush=True)
    print(f"output_dir\t{final_outdir}", flush=True)


if __name__ == "__main__":
    main()
