#!/usr/bin/env python3
"""Read-only acceptance checks for TF-MoDISco Test and Tomtom runners."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import subprocess
import tempfile
from pathlib import Path

import h5py
import modiscolite
import numpy as np


ROOT = Path(os.environ.get("PAUSING_PROJECT_ROOT", "/data/szhao_data/03_xijun"))
TOMTOM = Path("/data/szhao_data/software/miniconda3/envs/meme/bin/tomtom")
EXPECTED = {
    "05_results/02_models/ecoli/cnn/seed42/deepshap_formal_val_test_v1/tfmodisco_inputs_hypothetical_v1/test_confirmation_one_hot.npy": "24f97cc001fd3658cd0ed4daa2b63aeba9da0176d1bc0bf65db75c9905ebca4c",
    "05_results/02_models/ecoli/cnn/seed42/deepshap_formal_val_test_v1/tfmodisco_inputs_hypothetical_v1/test_confirmation_hypothetical_contribs.npy": "6602a95df7ba964fbaf02eecf06a6fbf02b33670eb5564a7713f853a356b1c0b",
    "05_results/02_models/ecoli/cnn/seed42/deepshap_formal_val_test_v1/tfmodisco_inputs_hypothetical_v1/test_confirmation_index.tsv": "15968dff15e8b4afeb66e3b4112082718c3c3494770d9a788ef8f9ac3f75c294",
    "05_results/02_models/ecoli/cnn/seed42/tfmodisco_test_confirmation_v1/test_confirmation_modisco_results.h5": "76e3994b0c4db7ed7d90d15ab9127595a34a07681693d9a8613d60707771cbcd",
    "02_reference/motif_databases/ecoli/regulondb_v12_all_tfbs.meme": "ce7583455c7f6e2e88eca84b8f5f8d5d88a344c9011a9d393fabf20fc379b3d1",
    "02_reference/motif_databases/ecoli/regulondb_v12_confirmed_strong_tfbs.meme": "b20ffb22bb64799c74c38066aebd812338253f3f71f2b2d2cae48991594aa99b",
    "02_reference/motif_databases/bsubtilis/collectf_bsub168_min3.meme": "0884bf935e34357f6cd27ed414b9452908b08a996849be04c80c81660f3c9bc1",
    "02_reference/motif_databases/bsubtilis/regprecise_bsub168_min3.meme": "0f134104fe8a0913d93338323035836b1544abee99c95df026c858653acf26b3",
    "02_reference/motif_databases/bsubtilis/known_tf_motif_manifest.tsv": "5a6a43a7ce10b37054ba6cd11979421e942889e98536f8876de0a67eba8581c4",
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def add(rows: list[dict[str, str]], check: str, observed: object, expected: object) -> None:
    rows.append(
        {
            "check": check,
            "observed": str(observed),
            "expected": str(expected),
            "status": "PASS" if observed == expected else "FAIL",
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = ROOT.resolve(strict=True)
    output = args.output.resolve(strict=False)
    if root != Path("/data/szhao_data/03_xijun") or root not in output.parents:
        raise SystemExit("unexpected project or output root")

    rows: list[dict[str, str]] = []
    for relative, expected in EXPECTED.items():
        path = root / relative
        add(rows, f"sha256:{relative}", digest(path), expected)

    input_root = root / "05_results/02_models/ecoli/cnn/seed42/deepshap_formal_val_test_v1/tfmodisco_inputs_hypothetical_v1"
    one_hot = np.load(input_root / "test_confirmation_one_hot.npy", mmap_mode="r")
    hypothetical = np.load(input_root / "test_confirmation_hypothetical_contribs.npy", mmap_mode="r")
    add(rows, "ecoli_test_one_hot_shape", tuple(one_hot.shape), (5190, 4, 201))
    add(rows, "ecoli_test_hypothetical_shape", tuple(hypothetical.shape), (5190, 4, 201))

    h5_path = root / "05_results/02_models/ecoli/cnn/seed42/tfmodisco_test_confirmation_v1/test_confirmation_modisco_results.h5"
    with h5py.File(h5_path, "r") as handle:
        patterns = sorted(x for x in handle["pos_patterns"] if x.startswith("pattern_"))
        retained = sum(int(np.ravel(handle["pos_patterns"][name]["seqlets"]["n_seqlets"][...])[0]) for name in patterns)
        add(rows, "ecoli_test_tfmodisco_window_size", int(handle.attrs["window_size"]), 201)
        add(rows, "ecoli_test_tfmodisco_positive_patterns", len(patterns), 7)
        add(rows, "ecoli_test_tfmodisco_retained_seqlets", retained, 2848)

    add(rows, "modisco_version", importlib.metadata.version("modisco"), "2.5.2")
    add(rows, "tomtom_executable", TOMTOM.is_file() and os.access(TOMTOM, os.X_OK), True)
    version = subprocess.check_output([str(TOMTOM), "-version"], text=True).strip()
    add(rows, "tomtom_version", version, "5.5.9")
    for species, folder in {
        "ecoli": "tomtom_regulondb_v3",
        "bsubtilis": "tomtom_known_tf_motifs_v1",
    }.items():
        marker = root / f"05_results/02_models/{species}/cnn/seed42/{folder}/TOMTOM_COMPLETE"
        marker_value = marker.read_text(encoding="utf-8").strip()
        rows.append(
            {
                "check": f"{species}_tomtom_marker",
                "observed": marker_value,
                "expected": "PASS or complete",
                "status": "PASS" if marker_value.lower() in {"pass", "complete"} else "FAIL",
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=output.parent, delete=False) as handle:
        writer = csv.DictWriter(handle, fieldnames=("check", "observed", "expected", "status"), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
        temporary = Path(handle.name)
    os.replace(temporary, output)
    failures = sum(row["status"] != "PASS" for row in rows)
    marker = output.with_name("MOTIF_REPRODUCIBILITY_PREFLIGHT_COMPLETE")
    marker.write_text("PASS\n" if failures == 0 else "FAIL\n", encoding="utf-8")
    print(json.dumps({"checks": len(rows), "failures": failures, "report": str(output)}, indent=2))
    if failures:
        raise SystemExit("motif reproducibility preflight failed")


if __name__ == "__main__":
    main()
