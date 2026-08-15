#!/usr/bin/env bash
# Central paths for the bacterial pausing reproducibility workspace.

export PROJECT_ROOT=/data/szhao_data/03_xijun
export METADATA_ROOT=${PROJECT_ROOT}/01_metadata
export REFERENCE_ROOT=${PROJECT_ROOT}/02_reference
export WORKFLOW_ROOT=${PROJECT_ROOT}/03_workflow
export SRA_ROOT=${PROJECT_ROOT}/04_data/00_sra
export FASTQ_ROOT=${PROJECT_ROOT}/04_data/01_fastq
export TRIMMED_FASTQ_ROOT=${PROJECT_ROOT}/04_data/02_trimmed_fastq
export BAM_ROOT=${PROJECT_ROOT}/04_data/03_bam
export PAUSE_DATA_ROOT=${PROJECT_ROOT}/04_data/04_pause_sites
export FROZEN_INPUT_ROOT=${PROJECT_ROOT}/04_data/frozen_inputs
export RESULTS_ROOT=${PROJECT_ROOT}/05_results
export PAUSE_SITE_RESULTS_ROOT=${RESULTS_ROOT}/01_pause_sites
export MODEL_RESULTS_ROOT=${RESULTS_ROOT}/02_models
export INTERPRETATION_RESULTS_ROOT=${RESULTS_ROOT}/03_interpretation
export CROSS_SPECIES_RESULTS_ROOT=${RESULTS_ROOT}/04_cross_species
export FIGURE_SOURCE_ROOT=${RESULTS_ROOT}/06_figure_source_data
export ENVIRONMENT_ROOT=${PROJECT_ROOT}/06_environment
export AUDIT_ROOT=${PROJECT_ROOT}/07_audit
