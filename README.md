# MicroPause

Deep-learning model for identifying RNA polymerase pausing sites in microbes
at single-nucleotide resolution. This repository includes the model code and
the analysis code used for the accompanying manuscript.

> Status: early development. The repository layout is stable; individual
> modules are being migrated from the private working repository.

## Repository layout

```
MicroPause/
├── micropause/            # core python package (model, data, training)
│   ├── model.py           # network architecture
│   ├── data.py            # dataset / bigwig & fasta loading
│   ├── train.py           # training loop
│   ├── predict.py         # inference on new windows / genomes
│   ├── interpret.py       # DeepSHAP / contribution-score utilities
│   └── utils.py
├── configs/               # YAML configs for training & evaluation
├── pipeline/              # manuscript reproduction code (run in order)
│   ├── 1_data_preparation/
│   ├── 2_training/
│   ├── 3_evaluation/
│   ├── 4_model_explanation/
│   └── 5_figures/
├── notebooks/             # exploratory notebooks
├── tests/
└── docs/
```

## Installation

```bash
conda env create -f environment.yml
conda activate micropause
pip install -e .
```

## Quick start

TODO: add a minimal end-to-end example (download example bigWig/fasta,
run prediction, plot a pausing profile).

## Data

Raw sequencing data and reference genomes are **not** stored in this
repository. See `pipeline/1_data_preparation/README.md` for accession
numbers and download instructions.

## Citation

TODO: add citation once the manuscript is available.

## License

MIT (see `LICENSE`).
