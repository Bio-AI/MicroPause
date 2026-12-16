# MicroPause

MicroPause is an interpretable convolutional neural network
framework for bacterial transcriptional pause prediction
from local DNA sequences. It supports the investigation of
pause-associated sequence features and their cross-species
transferability between Escherichia coli and Bacillus subtilis.

## Repository structure

| Directory | Description |
|---|---|
| `workflow/01_ecoli/` | E. coli data preprocessing and dataset construction |
| `workflow/02_bsub/` | B. subtilis data preprocessing and dataset construction |
| `workflow/12_figure2_micropause_prediction/` | Within-species prediction and feature ablation |
| `workflow/13_figure3_micropause_interpretation/` | DeepSHAP attribution and TF-MoDISco analysis |
| `workflow/14_figure4_cross_species_prediction/` | Reciprocal cross-species prediction and training-size control |
| `workflow/15_figure5_transferability/` | Sequence features associated with cross-species detection |
| `environments/` | Software environment and version information |

## Software requirements

The analyses were conducted on Linux using Python, Conda,
and Slurm. Software versions and environment information
are provided in [environments/](environments/).

## Data availability

Public sequencing datasets, reference genomes, and additional
reference data are described in [data_sources.md](data_sources.md).

Cleaned sequence datasets, trained models, and selected
figure source data are included in the repository.

Raw sequencing reads and large intermediate files are
not included.

## Running the workflow

Activate the appropriate Conda environment before running
each analysis script.

For example, Figure 3A can be generated from the included
summary data using:

```bash
conda activate ai
python workflow/13_figure3_micropause_interpretation/00_scripts/05_plot_figure3a.py

```

For Slurm-based execution, the submission helper
`workflow/submit_job.py` can be used to preview job commands.
Add `--submit` to submit a job.

The original analysis scripts are organized within the
`00_scripts/` directory of each workflow section.
Re-running the complete workflow requires the external
reference data and intermediate files described in the
corresponding scripts.
