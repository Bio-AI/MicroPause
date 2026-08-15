#!/usr/bin/env python3
"""Rebuild species-specific Tomtom annotations from frozen local resources."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(os.environ.get("PAUSING_PROJECT_ROOT", "/data/szhao_data/03_xijun"))
HERE = ROOT / "03_workflow/05_interpretation/motif_database"
TOMTOM = Path("/data/szhao_data/software/miniconda3/envs/meme/bin/tomtom")
DATABASE_HASHES = {
    "ecoli/regulondb_v12_all_tfbs.meme": "ce7583455c7f6e2e88eca84b8f5f8d5d88a344c9011a9d393fabf20fc379b3d1",
    "ecoli/regulondb_v12_confirmed_strong_tfbs.meme": "b20ffb22bb64799c74c38066aebd812338253f3f71f2b2d2cae48991594aa99b",
    "bsubtilis/collectf_bsub168_min3.meme": "0884bf935e34357f6cd27ed414b9452908b08a996849be04c80c81660f3c9bc1",
    "bsubtilis/regprecise_bsub168_min3.meme": "0f134104fe8a0913d93338323035836b1544abee99c95df026c858653acf26b3",
    "bsubtilis/known_tf_motif_manifest.tsv": "5a6a43a7ce10b37054ba6cd11979421e942889e98536f8876de0a67eba8581c4",
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def controlled(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    root = ROOT.resolve(strict=True)
    if resolved != root and root not in resolved.parents:
        raise SystemExit(f"out-of-scope path: {resolved}")
    return resolved


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--species", required=True, choices=("ecoli", "bsubtilis"))
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--final-outdir", required=True, type=Path)
    parser.add_argument("--slurm-job-id", required=True)
    return parser.parse_args()


def run_tomtom(query: Path, database: Path, output: Path) -> None:
    subprocess.run(
        [str(TOMTOM), "-oc", str(output), "-dist", "pearson", "-min-overlap", "5", "-thresh", "1", str(query), str(database)],
        check=True,
    )


def main() -> None:
    args = parse_args()
    workdir = controlled(args.workdir)
    final_outdir = controlled(args.final_outdir)
    if workdir.exists() or final_outdir.exists() or workdir.is_symlink() or final_outdir.is_symlink():
        raise SystemExit("work or formal output directory already exists")
    if not TOMTOM.is_file() or not os.access(TOMTOM, os.X_OK):
        raise SystemExit(f"Tomtom unavailable: {TOMTOM}")

    reference = ROOT / "02_reference/motif_databases"
    for relative, expected in DATABASE_HASHES.items():
        path = reference / relative
        if path.is_file() and digest(path) != expected:
            raise SystemExit(f"frozen motif database hash mismatch: {path}")

    model = ROOT / f"05_results/02_models/{args.species}/cnn/seed42"
    if args.species == "ecoli":
        validation_h5 = model / "tfmodisco_validation_discovery_v2/validation_discovery_modisco_results.h5"
        test_h5 = model / "tfmodisco_test_confirmation_v1/test_confirmation_modisco_results.h5"
        fasta = ROOT / "02_reference/ecoli/ecoli_MG1655_NC_000913.3.fna"
        comparison = model / "tfmodisco_validation_test_comparison_v1/validation_motif_test_confirmation_summary.tsv"
        prepare = load_module("ecoli_prepare_tomtom", HERE / "ecoli_prepare_tomtom.py")
        summarize = HERE / "ecoli_summarize_tomtom.py"
        databases = {
            "confirmed_strong": reference / "ecoli/regulondb_v12_confirmed_strong_tfbs.meme",
            "all": reference / "ecoli/regulondb_v12_all_tfbs.meme",
        }
    else:
        validation_h5 = model / "tfmodisco_validation_discovery_v1/validation_discovery_modisco_results.h5"
        test_h5 = model / "tfmodisco_test_confirmation_v1/test_confirmation_modisco_results.h5"
        fasta = ROOT / "02_reference/bsubtilis/bsubtilis_168_NC_000964.3.fna"
        comparison = model / "tfmodisco_validation_test_comparison_v1/validation_motif_test_confirmation_summary.tsv"
        prepare = load_module("bsubtilis_prepare_tomtom", HERE / "bsubtilis_prepare_tomtom.py")
        summarize = HERE / "bsubtilis_summarize_tomtom.py"
        databases = {
            "collectf": reference / "bsubtilis/collectf_bsub168_min3.meme",
            "regprecise": reference / "bsubtilis/regprecise_bsub168_min3.meme",
        }
    for path in (validation_h5, test_h5, fasta, comparison, summarize):
        if not path.is_file() or path.is_symlink():
            raise SystemExit(f"invalid formal input: {path}")

    workdir.mkdir(parents=False, exist_ok=False)
    background, base_counts = prepare.fasta_background(fasta)
    prepare.export_tfmodisco_queries(validation_h5, "validation", workdir, background)
    prepare.export_tfmodisco_queries(test_h5, "test", workdir, background)

    for split in ("validation", "test"):
        query = workdir / f"{split}_tfmodisco_core_motifs.meme"
        for database_name, database in databases.items():
            run_tomtom(query, database, workdir / f"{split}_{database_name}")

    if args.species == "ecoli":
        command = [sys.executable, str(summarize), "--out-root", str(workdir), "--comparison-tsv", str(comparison)]
    else:
        command = [
            sys.executable,
            str(summarize),
            "--out-root",
            str(workdir),
            "--db-root",
            str(reference / "bsubtilis"),
            "--comparison-tsv",
            str(comparison),
        ]
    subprocess.run(command, check=True)

    qc = {
        "status": "pass",
        "species": args.species,
        "slurm_job_id": str(args.slurm_job_id),
        "tomtom_version": subprocess.check_output([str(TOMTOM), "-version"], text=True).strip(),
        "database_policy": "frozen local resources; no network download during analysis",
        "validation_h5_sha256": digest(validation_h5),
        "test_h5_sha256": digest(test_h5),
        "database_sha256": {name: digest(path) for name, path in databases.items()},
        "genome_base_counts": base_counts,
    }
    (workdir / "reproduction_qc.json").write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
    hashes = {
        str(path.relative_to(workdir)): digest(path)
        for path in sorted(workdir.rglob("*"))
        if path.is_file() and path.name not in {"result_manifest.json", "TOMTOM_COMPLETE"}
    }
    (workdir / "result_manifest.json").write_text(json.dumps({"status": "pass", "sha256": hashes}, indent=2) + "\n", encoding="utf-8")
    (workdir / "TOMTOM_COMPLETE").write_text("PASS\n", encoding="utf-8")
    os.replace(workdir, final_outdir)
    print(json.dumps(qc, indent=2))
    print(f"output_dir\t{final_outdir}")


if __name__ == "__main__":
    main()
