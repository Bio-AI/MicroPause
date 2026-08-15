# Predictive models

This directory contains the reproducible species-within modelling stage for
*Escherichia coli* MG1655 and *Bacillus subtilis* 168.

The formal dataset authority is the frozen strict500 table in:

- `04_data/frozen_inputs/ecoli/splits/block50kb_seed42_strict500_frozen/`
- `04_data/frozen_inputs/bsubtilis/splits/block50kb_seed42_strict500_frozen/`

The directory has two ordered components.

1. `01_build_features/` creates the common 1,827-column handcrafted feature
   matrix for RF and LR from the frozen rows. It must preserve row order,
   `window_id`, class label, and frozen split assignment.
2. `02_train_models/` fits RF, LR, and CNN using only the frozen split. RF and
   LR consume the matrix from component 1; CNN consumes the 201-bp oriented
   sequence in the frozen table directly.

The clean workspace has completed both feature construction and model
training.  Species-specific feature matrices are stored under
`05_results/02_models/<species>/01_features/`; RF, LR, and CNN training results
are stored under `05_results/02_models/<species>/02_training/`.  Completion
markers and result manifests must be checked before downstream use.

Formal CNN seeds are 42, 1, and 2. Hyperparameter selection must use training
and validation data only; the test set is reserved for the final evaluation.
