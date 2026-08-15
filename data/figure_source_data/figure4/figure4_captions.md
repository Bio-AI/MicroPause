# Figure 4 — captions (draft)

**Standing constraint:** these are pause-associated local sequence patterns, not
transcription-factor binding sites. Reproduction is a measured claim, not an
assertion.

---

## 4b — Representative validation/test pattern logos, *E. coli*

Contribution-weight logos (signed CNN attribution; letter height = per-base
contribution to the pause prediction, upward = promotes, downward = suppresses)
for two representative patterns, each shown as independently discovered on the
validation partition (left) and re-discovered on the held-out test partition
(right); both columns share a common y-axis. `n` = number of seqlets; `r` =
Pearson correlation of the pause-aligned contribution profile between partitions.
Top row: the dominant summit G-rich core (GG at 0/+1). Bottom row: a
lower-abundance upstream pattern. Of the 9 patterns TF-MoDISco discovered on the
validation partition, **8 were independently confirmed on the test partition**
(Tomtom-lite BH-q ≤ 0.05, same orientation, median pause-relative offset ≤ 5 bp)
and 2 met the strong one-to-one criterion (confirmed **and** reciprocal-best);
the two shown here are those 2. The full logo set is in Supplementary; the
per-pattern reproduction rate is quantified in 4d.

## 4c — Representative validation/test pattern logos, *B. subtilis*

As in 4b. Top row: the dominant near-deterministic summit T. Bottom row: an
upstream T-rich pattern. Of the 11 patterns discovered on the validation
partition, **10 were independently confirmed on the test partition** and 5 met
the strong one-to-one criterion; the two shown here are the two most abundant of
those 5. The full logo set is in Supplementary; the per-pattern reproduction rate
is quantified in 4d.

**Cross-species message (4b vs 4c):** both species encode pausing in
position-specific local sequence patterns that reproduce on an independent
partition, but the reproducible core differs by species — G-rich at the summit in
*E. coli*, T/pyrimidine-rich in *B. subtilis*.

## 4d — Validation-to-test reproduction rate, both species

Top: for each species, the patterns discovered on the validation partition,
classified by their fate on the held-out test partition — strong one-to-one
(independently confirmed **and** reciprocal-best match), confirmed only, or not
confirmed. *E. coli* 8/9 (89%) confirmed, 2 strong one-to-one; *B. subtilis*
10/11 (91%) confirmed, 5 strong one-to-one. Bottom: for every confirmed pattern,
the Pearson correlation of its pause-aligned contribution profile between the two
partitions (filled = strong one-to-one, open = confirmed only); dashed line at
r = 1. Median confirmed r = 0.844 (*E. coli*), 0.912 (*B. subtilis*).
Confirmation rule: Tomtom-lite BH-q ≤ 0.05 across all validation×test pattern
pairs, same transcript orientation, and median pause-relative offset ≤ 5 bp.
The reproduction is therefore a measured rate, not a claim rested on the two
representative examples in 4b/4c.

## 4e — HCR-restricted motif enrichment, independent test confirmation

Odds ratio (pause-positive vs matched-negative sequences) for the one
independently test-confirmed local sequence motif per species, on the
validation partition (open marker) and the held-out test partition (filled
marker); whiskers are 2000-replicate 50-kb block-bootstrap 95% CIs; dashed line
at OR = 1. *E. coli* motif `CGCAGTACTGCG`: validation OR 5.0, test OR 6.1
(test CI 5.2–7.2, BH-q = 2e-149). *B. subtilis* motif `ACAAACTCCTCC`:
validation OR 2.6, test OR 2.6 (test CI 2.2–3.2, BH-q = 4e-24). The odds ratio
is stable from validation to test in both species and every CI lower bound
exceeds 1.

**What 4e adds:** it is the only Figure 4 evidence that does not rest on the
CNN/DeepSHAP internal attribution — motif discovery (STREME) and enrichment
testing (Fisher exact + block bootstrap) are standard, independent methods, and
the confirmation is on a partition never used to define the analysis.

**Leakage guard (methods note).** The high-contribution region (HCR) — the
smallest contiguous window covering the top 5% highest-|DeepSHAP| positions
(*E. coli* −10..+4, *B. subtilis* −10..+5) — is defined from the VALIDATION
DeepSHAP only, and the per-motif score threshold is frozen on validation
negatives; the test partition is used only for the final confirmation. DeepSHAP
itself is computed on both partitions (Fig 4a shows the two profiles nearly
coincide) — 4a uses it descriptively, whereas 4e uses validation-only DeepSHAP
to define the analysis window, which must exclude test to avoid defining and
testing on the same data. The near-identical val/test profiles in 4a are what
make the validation-only HCR lose nothing.

**Motif count (methods note).** STREME was run with an E-value stopping rule
(`--evalue --thresh 0.05`, no `--nmotifs`), so the four validation-discovered
candidates per species are data-driven, not a fixed number; the funnel to one
confirmed motif per species reflects the strict test-stage filtering.

**Known-motif annotation.** Neither confirmed motif matched any known
transcription-factor motif (Tomtom q > 0.05 against RegulonDB for *E. coli*,
CollecTF/RegPrecise for *B. subtilis*) — reported as a single sentence, not a
panel. These are pause-associated local sequence motifs, not TF binding sites.
