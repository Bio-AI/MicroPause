# Train and evaluate models

This component contains one clean training script per formal model family:

- `train_rf.py`
- `train_logistic_regression.py`
- `train_cnn.py`

Each launcher must read frozen `train`, `val`, and `test` assignments; it may
not rerun block allocation or strict500 filtering. RF and LR must use the same
1,827 handcrafted features. CNN uses the same 201-bp oriented raw sequence
and is evaluated with seeds 42, 1, and 2.

All calculation is submitted through Slurm. Each completed run records input
hashes, split counts, random seed, metric definitions, and the SHA256 hashes of
the exact launcher, configuration, shared validation module, and model script
used for that run. The source hashes are stored as `source_code.sha256` in the
final result directory. This keeps one live script per task while making every
completed result traceable to the source code used at submission time.
