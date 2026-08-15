# Build handcrafted features

This component will create the feature matrix required by Random Forest and
logistic-regression models.

Input

- one species-specific frozen strict500 TSV from `04_data/frozen_inputs/`;
- its frozen split assignment and retained `window_id` list.

Output

- a matrix with 1,827 columns;
- row metadata keyed by `window_id`;
- the feature-name and feature-group tables;
- a QC report with row, class, split, finite-value, and schema checks.

The 10 formal feature groups are DNA shape (225), positional nucleotide (160),
stacking energy (21), RNA-DNA hybrid approximation (24), RNA hairpin/MFE (6),
G4 (32), GC/composition (15), 3-mer (64), 4-mer (256), and 5-mer (1,024).

Feature generation will run through Slurm in the existing `struct` and `ai`
environments as needed. It must not change the frozen input table.
