# Data sources

## Nascent RNA sequencing data

MicroPause was developed using publicly available wild-type
nascent RNA sequencing datasets from Escherichia coli and
Bacillus subtilis.

| Species | Data type | SRA accession | Source |
|---|---|---|---|
| E. coli | NET-seq | SRR24324338 | Bao et al. (2024) |
| E. coli | NET-seq | SRR24324339 | Bao et al. (2024) |
| E. coli | NET-seq | SRR24324340 | Bao et al. (2024) |
| E. coli | NET-seq | SRR1232430 | Larson et al. (2014) |
| B. subtilis | RNET-seq | SRR10987372 | Yakhnin et al. (2020) |
| B. subtilis | RNET-seq | SRR10987373 | Yakhnin et al. (2020) |
| B. subtilis | RNET-seq | SRR10987374 | Yakhnin et al. (2020) |

Raw sequencing data are available from the
[NCBI Sequence Read Archive](https://www.ncbi.nlm.nih.gov/sra).

The corresponding data retrieval and preprocessing scripts are
provided in:

- `workflow/01_ecoli/00_scripts/`
- `workflow/02_bsub/00_scripts/`

## Reference genomes and annotations

| Species | Strain | RefSeq accession | Assembly accession |
|---|---|---|---|
| E. coli | MG1655 | NC_000913.3 | GCF_000005845.2 |
| B. subtilis | 168 | NC_000964.3 | GCF_000009045.1 |

Reference sequences:

- [NC_000913.3](https://www.ncbi.nlm.nih.gov/nuccore/NC_000913.3)
- [NC_000964.3](https://www.ncbi.nlm.nih.gov/nuccore/NC_000964.3)

Genome annotations:

- [E. coli RefSeq annotation](https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/005/845/GCF_000005845.2_ASM584v2/)
- [B. subtilis RefSeq annotation](https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/009/045/GCF_000009045.1_ASM904v1/)

## Additional reference data

- E. coli: intrinsic terminator annotations from Supplementary
  Table S3 of Conway et al. (2014). Coordinates were converted
  from U00096.2 to NC_000913.3 using the provided reference
  alignment and coordinate conversion scripts.

- B. subtilis: wild-type intrinsic terminator annotations from
  Mandell et al. (2021), DOI: 10.7554/eLife.61880.
  [Supplementary file](https://cdn.elifesciences.org/articles/61880/elife-61880-supp2-v2.xlsx).

- Additional reference information from Bao et al. (2024) is
  available in the supplementary material of
  [DOI: 10.1093/nar/gkae209](https://doi.org/10.1093/nar/gkae209).

External reference files should be placed in the locations
specified by the corresponding preprocessing scripts.

## Processed datasets

Cleaned, matched pause and non-pause sequence datasets are
included in:

`workflow/12_figure2_micropause_prediction/01_cleaned_datasets/`

The datasets contain the 201-bp sequence windows used to
construct the 51-bp, 101-bp, and 201-bp model inputs.

Trained models and selected figure source data are also
included in the repository.

Raw sequencing reads, reference genomes, alignment files,
and large intermediate results are not distributed with
this repository.
