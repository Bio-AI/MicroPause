# GFF-completed primary six-region mask v1

Five TU/transcript-aware categories come from all previously built source-tagged candidate intervals. The lowest-priority internal CDS background is completed with every reference-GFF protein-coding CDS interior after excluding 50 nt from each gene end. This conservative exclusion avoids placing unknown gene-start or gene-stop neighborhoods into the reference category.

Masks are strand-specific and mutually exclusive. Priority is TSS, leader, first-CDS start, terminal-CDS stop, TTS trailer, internal CDS. Formal pause summaries contain counts only; no coverage denominator, rate, confidence interval, bootstrap, or statistical test was calculated.
