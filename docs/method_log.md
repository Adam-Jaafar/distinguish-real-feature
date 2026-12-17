# Method log

This log records the baseline, the evaluation split and each change to the method, with the reason for it, as the project guidance asks.

## Evaluation split

- Only the 30 `dev` labels in `dev_labels.csv` are used. The 60 `test` cases are never labelled, scored or inferred by hand. They enter the pipeline only as unlabelled images: once to look at failure modes, once for label-free noise estimates (the apoferritin envelope scatter), and finally in `outputs/predictions.csv`.
- Scores use `evaluate.challenge_score`, a re-implementation of the official `score_origin.py`: macro-F1 × 100 on all cases, averaged with macro-F1 on graphene and apoferritin. The prediction file was also checked with the official scorer, by treating the dev cases as the scored split.
- Generalisation is estimated by leave-one-out. Each dev case is held out, every learned threshold is refitted on the other 29 cases (`classify.fit_thresholds`), and the held-out case is classified. This gives a pessimistic estimate; the in-sample score gives an optimistic one.

## Baseline

The public `baseline.py` registers each series by the stage log. It then applies fixed thresholds to:

- hot pixels (> 3.5× the local median),
- column ratio,
- residual shift,
- the drop of correlation with frame 0, where "one jump" means instrument and "keeps going" means beam.

It scores 50.2 on the hidden test set. On dev it gets 17/30 (final 51.2). It calls 9 of the 10 sample cases instrument or beam.

## Changes and reasons

1. **Detector defects are measured as residuals fixed in detector coordinates.** Each frame is compared with the median of the other frames, shifted into its coordinates by the stage log. *Reason:* the baseline's local-median hot-pixel test fires on single-pixel-sharp atom columns (Si and SrTiO₃ sample cases had hundreds of "hot" pixels). Comparing against the stage-shifted other frames cancels the specimen and keeps only what stays on the detector. A defect also needs consistency: persistent pixels must make up at least half of the hot pixels in an affected frame. Without that, misregistered SrTiO₃ atom columns (case-072) pass the test.
2. **Registration uses Bragg-suppressed phase correlation, solved over all ten frame pairs.** *Reason:* a lattice correlates with itself at every lattice vector. The least-squares misfit separates real drift, where the pairwise measurements agree, from lattice ambiguity, where they do not. The drift thresholds come from the README's 0.02 nm readout error (0.14 nm jump, 0.08 nm/frame), above the ≤ 0.03 nm/frame creep seen in every class.
3. **Every comparison is made on the common field of view of a registered frame pair.** *Reason:* stage moves of up to 29 px change which part of the specimen sits in the window, for example an Au particle approaching the edge.
4. **Spectral changes are split into an envelope part and an oscillating (Thon-ring) part.** *Reason:* every apoferritin series and some Au/Si series have directionally blurred early frames, and the blur stops abruptly. This happens in sample cases too. Blur only changes the envelope, while a defocus or astigmatism step moves the Thon rings. Detected blur boundaries are skipped by the step rules.
5. **A progressive index (dissimilarity of frames ≥ 2 apart over the largest neighbour dissimilarity) replaces "jump vs keeps going" on raw correlations.** *Reason:* it is measured above the noise floor and on aligned pairs. It separates steps (≤ 1) from accumulating damage, and it is independent of dose metadata.
6. **Physics priors.** These are the README material facts, the graphene knock-on threshold (≈ 86 kV) and the apoferritin critical exposure (Grant & Grigorieff 2015, ≈ 14 e/Å² at 10 Å). *Reason:* apoferritin fades with dose in every class, so contrast loss alone cannot tell a sample at 9 e/Å² from beam damage at 15 e/Å². The priors are documented physics, not labels. The image-only variant remains an ablation; it does not reproduce every prediction.
7. **Specimen-specific optics-step evidence:**
   - Au and Si: Thon-ring change, or similarity of aligned frames.
   - SrTiO₃: lattice-power step (a crystal without amorphous film shows no Thon rings).
   - Graphene: similarity relative to the series' own noise level.
   - Apoferritin: envelope and contrast steps within the sharp frames.

   *Reason:* the evidence that carries information differs by specimen, and the README states that knowing the material is fair.
8. **Thresholds and confidence.** Learned thresholds sit in the dev gap, kept further from the negatives than a max-margin fit would place them, and each decision reports `log(evidence / threshold)` as its margin. *Reason:* leave-one-out showed the sample class has a tail. A max-margin fit on 1–4 negatives misclassifies the held-out sample nearest the threshold. Near-threshold decisions are therefore reported as low confidence instead of hidden.

9. **Full-scale detector clipping is checked separately.** Challenge frames are 16-bit counts, so exact 65,535 values are not treated as ordinary bright pixels. At least three saturated coordinates must repeat across frames and account for at least half of the largest per-frame saturation count. These coordinates are repaired before Fourier features are calculated. *Reason:* the colleagues' notes call out saturated pixels in case-073; the dev series has 12 such coordinates in frames 3 and 4. The existing residual-based detector rule already called that case instrument, so this change makes the mechanism explicit and protects later spectral features from clipping artifacts.

10. **The ready-to-submit file is tracked.** `scripts/run_pipeline.py` now writes the official `case,origin` file to both the ignored local `outputs/` directory and `submission/predictions.csv`. *Reason:* the prediction artifact can be reviewed and pushed with the source while the supplied images and intermediate run data stay out of Git.

11. **Low-confidence optics/structure steps need corroboration.** The original LOO run had five sample cases labeled instrument, with selected step margins from 0.03 to 0.37. Instrument steps now need a margin of 0.4 or an independent large unlogged-displacement cue. The cue only corroborates a weak optics/structure step; the ordinary drift rule still requires mutually consistent registrations. *Reason:* a borderline value from a single spectrum/image statistic was not enough evidence by itself. The five earlier errors were corrected, and case-021's weak instrument call remained because the displacement cue was also present.

12. **The final challenge submission uses dev-fitted thresholds.** The pipeline fits learned thresholds on all 30 public dev labels before applying the classifier to all 90 cases. The test labels are not loaded.

## Results at the time of writing

- **Default-cutoff in-sample dev:** 29/30, final 94.1.
- **All-dev fitted-threshold in-sample dev:** 30/30, final 100.0.
- **Original leave-one-out:** 25/30, final 76.6.
- **Refined leave-one-out:** 30/30, final 100.0.
- **Nested threshold-selection leave-one-out:** 30/30, final 100.0; cutoff 0.4 in 28 folds and 0.6 in two.
- **Public baseline on dev:** 17/30, final 51.2.
- **Test model output counts:** 19 sample, 21 instrument and 20 beam. These are prediction counts only; test truth is unavailable, so they are not a score or evidence that the test classes are balanced.

## Evaluation qualification and 2026-12-17 update

The 100.0 in-sample and refined LOO development scores are not expected test scores. The rule and confidence guard were refined after examining the same 30 development cases. Nested cutoff selection excludes each outer held-out case from cutoff selection, but does not remove this design-stage influence. These results are development diagnostics, not independent estimates. Test labels remain unavailable, so no test score is reported.

The saturation path adds explicit full-scale pixel evidence and repairs those pixels before image comparison. It does not introduce a new label-based cutoff: the minimum of three repeated saturated coordinates and 50% fixed-coordinate ratio are detector criteria. External published TEM figures now provide qualitative beam-damage checks; because they are not raw five-frame series with stage logs, they are not counted as numerical classifier tests. Re-run `python scripts/run_pipeline.py`, `python scripts/validate.py`, and `python scripts/make_report.py` to regenerate local metrics, the tracked challenge-format prediction file, and the PDF report.

See `reports/Problem_1.10_report.pdf`.
