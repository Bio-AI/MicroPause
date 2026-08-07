# Bacterial RNA Polymerase Pausing: Project Map and Research Plan

**Status:** active project map; created 2026-08-07.  
**Canonical analysis scope:** *E. coli* MG1655 and *B. subtilis* 168 only.

## Central question

Are bacterial RNA polymerase pause sites encoded by local sequence and DNA-shape information around a shared pause summit, and which predictive rules are shared versus species-specific between *E. coli* and *B. subtilis*?

## Research hypotheses

1. A common, leakage-controlled 201-bp shared-summit framework can predict pausing within each species.
2. Nucleotide identity near the pause centre and sequence-derived DNA shape provide reproducible predictive information in both species; this is predictive evidence, not independent causal proof for DNA shape.
3. Cross-species predictions retain above-random signal but are weaker and directionally asymmetric, consistent with shared local architecture plus species-specific implementation.
4. Reproducible high-contribution local patterns can be confirmed in independent Test data, but are not labelled as transcription-factor binding sites without external supporting evidence.

## Specific aims and current status

| Aim | Evidence and analysis design | Status |
|---|---|---|
| Define robust pause sites | RNA-strand-corrected 3′ ends; paraclu; support ≥2; shared summit; 201-bp windows | Complete in both species |
| Test within-species prediction | Stratified matched negatives; frozen block50kb + strict500 split; RF/LR/CNN | Complete in both species |
| Identify predictive determinants | Group permutation; ablation; single-feature permutation; DeepSHAP | Complete |
| Test local-pattern reproducibility | Validation TF-MoDISco discovery; independent Test confirmation; Tomtom; HCR enrichment | Complete |
| Test shared and species-specific rules | Bidirectional frozen-Test RF/LR/CNN transfer and controls | Complete |
| Add transcription-unit context | TSS/leader/CDS/TTS occurrence analysis | Active biological supplement; not a replacement for the core predictive narrative |

## Primary manuscript narrative

1. Pause sites are defined in a consistent two-species framework.
2. Local 201-bp sequence context predicts pausing within species, with CNN as the strongest tested model.
3. DNA shape and pause-centre-proximal nucleotide features have reproducible incremental predictive importance.
4. The central local architecture is partly transferable across species, but cross-species transfer is weaker and asymmetric.
5. Thus, pausing has a shared local predictive architecture with species-specific sequence realization.

## Scientific boundaries

- Do not mix historical 500-bp windows, older negatives, or older splits with the formal 201-bp strict500 mainline.
- Do not call DNA shape an independently proven causal mechanism.
- Do not call TF-MoDISco or HCR motifs TF binding sites without significant database matches and additional evidence.
- Do not equate above-random transfer with a fully conserved motif.
- Treat transcript-aware regional pausing as a biological supplement unless it develops a clear, independently supported manuscript role.

## Server directory logic

| Class | Server areas | Rule |
|---|---|---|
| Protected inputs | `ref/`, `resources/`, `SRR*` sample directories | Preserve; no cleanup by appearance |
| Protected formal results | `results/consensus_summit10_l200`, `model_input`, `model_rf`, `model_lr`, `model_cnn`, `model_comparison`, `model_interpretation`, `validity_controls_v1` | Preserve exactly; formal evidence and reproducibility |
| Active supplement | `results/tu_operon_context_annotation_v1` | Preserve while biological-context analysis is under review |
| Review candidates only | historical `results/gene_structure_pausing_*` branches and non-formal helper scripts | Audit dependencies, outputs and manuscript relevance before proposing any deletion |
| Explicitly protected area | `author_processed/` if present | Never reorganize or delete without path-by-path approval |

## Cleanup policy

1. First create a read-only inventory with absolute paths, real paths, file counts, sizes, modification times, symlink status and completion markers.
2. Classify each item as **protect**, **active**, **review**, or **literal deletion candidate**.
3. Present literal deletion targets to the user and wait for explicit approval.
4. Do not move formal paths merely to make the tree look neater; use this map and an audit manifest to make the existing structure legible.

## Immediate next actions

1. Review the read-only cleanup audit generated on 2026-08-07.
2. Decide whether the historical gene-structure branches are retained as reproducibility history, archived, or proposed for deletion.
3. Approve or reject each exact deletion candidate; no broad deletion pattern is permitted.
4. Continue manuscript-oriented figure and Results planning after the project map is stable.
