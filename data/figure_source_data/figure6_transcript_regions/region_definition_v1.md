# Transcript-aware region construction v1 (pre-statistics)

This stage creates annotation-derived candidate intervals only. It does not read pause calls or coverage, calculate rates, bootstrap intervals, or test hypotheses.

Six categories use transcription orientation: TSS first 50 nt; remaining noncoding leader; first-CDS first 50 nt; internal CDS after first-start and terminal-stop exclusions; terminal-CDS last 50 nt; and last up-to-50 nt noncoding trailer nearest the transcript 3-prime boundary.

E. coli raw GSE117273 TUs remain tagged candidates. Five-base TSS/TTS agreement and exact ordered-gene-list TU overlap are QC only, not an implicit consensus filter. B. subtilis uses BSGatlas transcript models only when a Parent-linked CDS exists.

Before statistics, build one mutually exclusive mask with fixed priority: TSS, leader, first-CDS start, terminal-CDS stop, TTS trailer, internal CDS; then review mappable coverage and pause assignment QC.
