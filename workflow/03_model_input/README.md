# Model-input construction

This directory is the sole formal code set for the model-input stage. It starts from stage-1 shared summits and ends with one frozen `block50kb + strict500` table shared by RF, LR, and CNN.

## Scientific sequence

1. `make_positive_windows.py`: retains complete, ACGT-only, strand-oriented 201-bp windows centred on each shared summit.
2. `build_matched_windows.py`: creates one same-strand, same-context negative per positive. Negatives do not overlap any l200 cluster, summit10 interval, consensus event, or positive window; matching prioritises local RNA 3-prime background, GC, and gene-relative position or intergenic distance.
3. `freeze_block_split.py`: assigns 50-kb genomic blocks to Train/Validation/Test (70/15/15), then removes every window within <=500 bp of a window in a different split. The resulting retained table is the sole model input.

`model_input_species.tsv` records reference, chromosome length, formal sample IDs, the expected source-positive count (35,120 / 22,212), and the frozen strict500 row count (69,726 / 44,150 for *E. coli* / *B. subtilis*). A future rerun fails rather than silently accepting a different dataset.

## Important historical correction

The old B. subtilis script created the strict500-frozen table centrally. Old E. coli model scripts recomputed the same strict500 filter repeatedly. The clean workflow centralises this filter once, writes `strict500_retained_window_ids.tsv`, a manifest, split QC, and the frozen table for every downstream model.

## Current status

The migrated workspace contains frozen final tables but not the fresh stage-1 BAM-derived output needed to run this stage. These scripts are therefore stored and syntax-checked only; no result is recalculated or overwritten now.
