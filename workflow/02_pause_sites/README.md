# Pause-site calling

This directory contains the only formal code set for stage 1: calling shared pause summits. It does not create 201-bp windows, matched negatives, or strict500 splits; those steps belong to `02_model_input`.

## Frozen parameters

| Item | Formal setting |
|---|---:|
| RNA 3-prime count | MAPQ >= 10; exclude SAM flags 4, 256, 2048 |
| RNA-strand correction | BAM reverse -> RNA plus at alignment end; BAM forward -> RNA minus at alignment start |
| paraclu | `minValue=30` |
| paraclu cut | length <= 200 bp; density increase >= 2 |
| Summit window | summit +/- 10 bp |
| Reproducibility | strand-specific support >= 2 formal samples |
| Shared summit | one 1-bp maximum of aggregate RNA 3-prime signal per merged consensus event |

## Files

- `pause_site_samples.tsv`: the nine formal samples and the expected clean-workspace BAM/reference paths. It deliberately excludes `SRR22364534`.
- `call_sample_pause_sites.py`: creates RNA 3-prime counts, paraclu clusters, and per-sample summit windows.
- `build_consensus_events.py`: makes strand-specific support>=2 fragments and merged consensus events.
- `select_shared_summits.py`: chooses one aggregate-signal summit per consensus event.
- `run_pause_site_pipeline.sbatch`: the only Slurm entry point.

## Current migration status

The curated workspace contains frozen downstream inputs/results, but intentionally does **not** contain FASTQ or BAM files. Therefore this code is written and syntax-checked now, but must not be submitted until a future mapping stage has written the formal BAM/BAI files at the paths declared in `pause_site_samples.tsv`.

`05_results/01_pause_sites/` already contains migrated frozen evidence and must not be overwritten. When the BAM inputs exist and a separately audited new result location has been approved, submit one species at a time from this directory, explicitly naming that new location:

```bash
sbatch run_pause_site_pipeline.sbatch ecoli /data/szhao_data/03_xijun/05_results/pause_sites_rebuilt/ecoli
sbatch run_pause_site_pipeline.sbatch bsubtilis /data/szhao_data/03_xijun/05_results/pause_sites_rebuilt/bsubtilis
```

The launcher refuses an existing final result directory, writes a job-specific work directory, checks both QC tables for `status=PASS`, and then publishes the complete species result atomically at the path given at submission time.
