# Software environments

MicroPause analyses were conducted on a Linux system
using four Conda environments:

- `ruiyan`: sequencing data preprocessing and pause-site identification.
- `ai`: model training, performance evaluation, DeepSHAP attribution,
  cross-species prediction, and downstream analyses.
- `tangermeme`: selected sequence interpretation analyses.
- `tfmodisco`: TF-MoDISco pattern discovery and characterization.

The principal software versions and available package build
identifiers are recorded in `software_versions.tsv`.

The version table documents the original analysis environments
and is not a complete dependency lockfile.

BBMap (Clumpify) is an additional external dependency for
the relevant sequencing preprocessing step.

Slurm is required for submitting cluster-based jobs.
Resource settings may be adjusted for other computing systems.

Read alignment was performed using Bowtie 1.3.1.
Minimap2 2.31 was used for reference coordinate conversion.
Bowtie2 is recorded as installed software but was not used
for the primary read alignment workflow.
