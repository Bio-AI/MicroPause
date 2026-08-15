# Model input contract

The frozen strict500 tables are the only label/split authority for all models.

| Model | Input | Formal requirement |
|---|---|---|
| RF | 1,827-feature matrix + frozen retained IDs | Train only on the frozen Train rows; evaluate frozen Validation and Test rows. |
| L2 LR | Same 1,827-feature matrix + frozen retained IDs | Standardise using Train only; tune C on Validation only. |
| CNN | `*_posneg201.strict500_frozen.tsv` sequence column | One-hot encode the 201-bp sequence; Train/Validation/Test remain unchanged. |

CNN uses model seeds 42, 1, and 2. RF and LR use seed 42. Every run must verify the frozen IDs, labels, split names, 201-bp length, and cross-split strict500 condition before fitting.

## Audit finding from the historical project

The E. coli handcrafted feature matrix was first made for 70,240 matched rows, then filtered with retained strict500 IDs inside model scripts. The B. subtilis feature matrix was already built for its 44,150 frozen rows. A clean workflow must remove this asymmetry: construct the 1,827-feature matrix from the frozen strict500 table for **both** species before RF/LR training.

Therefore the next code task is `build_handcrafted_features.py`; it precedes the RF/LR/CNN training launcher. No model-training script should be written until this input contract is implemented and validated.
