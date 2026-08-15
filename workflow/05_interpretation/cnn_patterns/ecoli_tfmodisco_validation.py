#!/usr/bin/env python3

import json
import os
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(os.environ.get("PAUSING_PROJECT_ROOT", "/data/szhao_data/03_xijun"))
MODEL_ROOT = PROJECT_ROOT / "05_results/02_models/ecoli/cnn/seed42"
BASE = MODEL_ROOT / "tfmodisco_validation_discovery_v2"
H5_PATH = BASE / "validation_discovery_modisco_results.h5"
INDEX_PATH = MODEL_ROOT / "deepshap_formal_val_test_v1/tfmodisco_inputs_hypothetical_v1/validation_discovery_index.tsv"
STDOUT_PATH = Path(os.environ.get("ECOLI_TFMODISCO_VALIDATION_LOG", "/home/szhao/log/codex_jobs/tfm_val_v2_285843.out"))


def numeric_pattern_sort(name):
    return int(name.rsplit("_", 1)[1])


index = pd.read_csv(INDEX_PATH, sep="\t")
stdout_text = STDOUT_PATH.read_text(errors="replace")
match = re.search(r"Using (\d+) positive seqlets", stdout_text)
extracted_positive_seqlets = int(match.group(1)) if match else None

pattern_rows = []
all_example_indices = set()
all_checks_pass = True

with h5py.File(H5_PATH, "r") as handle:
    top_level_keys = sorted(handle.keys())
    saved_window_size = int(handle.attrs["window_size"])

    for metacluster in ("pos_patterns", "neg_patterns"):
        if metacluster not in handle:
            continue

        pattern_names = sorted(
            [
                name
                for name in handle[metacluster].keys()
                if name.startswith("pattern_")
            ],
            key=numeric_pattern_sort,
        )

        for pattern_name in pattern_names:
            pattern = handle[metacluster][pattern_name]
            sequence = pattern["sequence"][...]
            contrib = pattern["contrib_scores"][...]
            hypothetical = pattern["hypothetical_contribs"][...]
            seqlets = pattern["seqlets"]
            starts = seqlets["start"][...].astype(int)
            ends = seqlets["end"][...].astype(int)
            example_indices = seqlets["example_idx"][...].astype(int)
            reverse_complement = seqlets["is_revcomp"][...].astype(bool)
            stored_n_seqlets = int(np.ravel(seqlets["n_seqlets"][...])[0])

            midpoint_relative_to_pause = (starts + ends) / 2.0 - 100.0
            finite = bool(
                np.isfinite(sequence).all()
                and np.isfinite(contrib).all()
                and np.isfinite(hypothetical).all()
            )
            valid_example_indices = bool(
                np.all((example_indices >= 0) & (example_indices < len(index)))
            )
            valid_coordinates = bool(
                np.all(
                    (starts >= 0)
                    & (ends <= 201)
                    & (ends > starts)
                )
            )
            counts_consistent = bool(
                stored_n_seqlets
                == len(starts)
                == len(ends)
                == len(example_indices)
            )

            all_checks_pass &= (
                finite
                and valid_example_indices
                and valid_coordinates
                and counts_consistent
            )
            all_example_indices.update(example_indices.tolist())

            pattern_rows.append(
                {
                    "metacluster": metacluster,
                    "pattern": pattern_name,
                    "n_seqlets": stored_n_seqlets,
                    "motif_length": int(sequence.shape[0]),
                    "motif_channels": int(sequence.shape[1]),
                    "median_seqlet_midpoint_relative_to_pause": float(
                        np.median(midpoint_relative_to_pause)
                    ),
                    "q25_seqlet_midpoint_relative_to_pause": float(
                        np.quantile(midpoint_relative_to_pause, 0.25)
                    ),
                    "q75_seqlet_midpoint_relative_to_pause": float(
                        np.quantile(midpoint_relative_to_pause, 0.75)
                    ),
                    "fraction_midpoint_within_10bp": float(
                        np.mean(np.abs(midpoint_relative_to_pause) <= 10)
                    ),
                    "fraction_reverse_complement": float(
                        np.mean(reverse_complement)
                    ),
                    "unique_examples": int(np.unique(example_indices).size),
                    "finite_values": finite,
                    "valid_example_indices": valid_example_indices,
                    "valid_coordinates": valid_coordinates,
                    "counts_consistent": counts_consistent,
                }
            )

pattern_table = pd.DataFrame(pattern_rows)
pattern_table.to_csv(BASE / "pattern_seqlet_qc.tsv", sep="\t", index=False)

positive_rows = pattern_table[pattern_table["metacluster"] == "pos_patterns"]
negative_rows = pattern_table[pattern_table["metacluster"] == "neg_patterns"]
retained_positive_seqlets = int(positive_rows["n_seqlets"].sum())

summary = {
    "status": "pass" if all_checks_pass else "fail",
    "slurm_job_id": "285843",
    "slurm_wrapper_state": "FAILED",
    "slurm_wrapper_exit_code": "1:0",
    "core_tfmodisco_calculation": "completed",
    "wrapper_failure_stage": "post-run QC only",
    "wrapper_failure_reason": (
        "The original QC attempted to convert the length-1 n_seqlets dataset "
        "directly to int. The HDF5 had already been saved."
    ),
    "validation_examples": int(len(index)),
    "unique_validation_window_ids": bool(index["window_id"].is_unique),
    "saved_window_size": saved_window_size,
    "top_level_keys": top_level_keys,
    "positive_patterns": int(len(positive_rows)),
    "negative_patterns": int(len(negative_rows)),
    "extracted_positive_seqlets_before_pattern_filtering": (
        extracted_positive_seqlets
    ),
    "retained_positive_seqlets_in_patterns": retained_positive_seqlets,
    "positive_seqlets_not_retained_in_final_patterns": (
        None
        if extracted_positive_seqlets is None
        else extracted_positive_seqlets - retained_positive_seqlets
    ),
    "retained_fraction": (
        None
        if extracted_positive_seqlets in (None, 0)
        else retained_positive_seqlets / extracted_positive_seqlets
    ),
    "unique_validation_examples_with_retained_seqlets": len(
        all_example_indices
    ),
    "output_h5": str(H5_PATH),
    "output_h5_bytes": H5_PATH.stat().st_size,
    "all_pattern_qc_checks_pass": bool(all_checks_pass),
    "pattern_table": str(BASE / "pattern_seqlet_qc.tsv"),
}

with open(BASE / "tfmodisco_run_qc_recovered.json", "w") as handle:
    json.dump(summary, handle, indent=2)

if not all_checks_pass:
    raise SystemExit("Recovered TF-MoDISco HDF5 QC failed")

(BASE / "TFMODISCO_VALIDATION_DISCOVERY_COMPLETE").write_text(
    "complete_after_independent_hdf5_qc\n"
)

print(json.dumps(summary, indent=2))
