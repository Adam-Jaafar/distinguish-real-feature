# Problem 1.10 analysis report

**Question:** For a five-frame TEM series, decide whether the observed change is caused by the sample, the instrument, or the electron beam.

**Deliverable:** [`../submission/predictions.csv`](../submission/predictions.csv) contains 60 test predictions in the required `case,origin` format. The detailed, illustrated version of this report is [`Problem_1.10_report.pdf`](Problem_1.10_report.pdf).

## What the program does

The challenge supplies 90 simulated TEM series. Each series has five 112 × 112 detector images, stage coordinates, and acquisition metadata. Thirty cases have public development labels; sixty are test cases whose labels are withheld. The program loads the manifest and images, derives evidence from each series, applies a readable rule sequence, and writes one prediction for each test case. It does not connect to or operate an SEM.

### Evidence extraction

1. **Detector defects.** The raw 16-bit frames are checked for pixels at full scale (65,535). Three or more coordinates must be saturated in multiple frames, with repeated coordinates accounting for at least half of the largest per-frame saturation count. The method separately compares each normalized frame against the median of the other frames shifted into its detector coordinates using the stage log. Persistent isolated hot pixels and gain columns are identified from robust residual scores. Detected pixels and columns are repaired before Fourier analysis.
2. **Stage consistency.** Every frame pair is registered by phase correlation after suppressing periodic Bragg peaks. The logged stage movement is subtracted. A least-squares fit combines the ten residual shifts into one unlogged position per frame. A drift decision requires both a sufficiently large movement and agreement among pairwise measurements, which helps reject false matches between lattice peaks.
3. **Optics and structure.** Registered frame pairs are compared only over their shared field of view. Features include high-pass image similarity, crystalline Bragg power, diffuse power, the smooth spectral envelope, oscillating Thon-ring patterns, and low-pass contrast. A directional-anisotropy measure flags abrupt blur boundaries so they do not masquerade as focus steps.
4. **Time evolution.** Pairwise differences are combined into a trajectory. The progressive index compares dissimilarity across non-neighboring frames with the largest neighboring change: a single step is usually near or below one, while cumulative change can exceed it. Separate material-specific signatures track lattice loss, graphene high-frequency loss and hole-like low-frequency growth, and soft-matter contrast loss.

### Classification rules

The classifier applies evidence in this order:

1. Repeated clipping, a persistent detector defect, or consistent unlogged motion → **instrument**.
2. Cumulative change with a material-appropriate damage signature → **beam**, when the challenge’s material/dose facts allow that mechanism. The code uses the challenge’s UiO-66, Au/Si/SrTiO₃ facts, an approximately 86 kV graphene knock-on gate, and an approximately 14 e⁻/Å² apoferritin exposure gate.
3. A specimen-specific one-step change in Thon rings, lattice power, envelope, or registered image similarity → **instrument** when its log-evidence margin is at least 0.4. A weaker step is accepted only if the separate stage-registration measure also shows a large unlogged displacement. The ordinary drift rule still requires consistent pairwise registrations.
4. If none of these conditions fire, the image change follows the logged stage movement → **sample**.

Each prediction also records a reason, the margin `log(evidence / threshold)`, a high/medium/low confidence label, an artifact or damage type, and an estimated onset frame. A sample decision reports the closest alternative rule as a note. The PDF appendix lists each case and its rationale.

## Analysis and current results

The official score is macro-F1 × 100 across the scored cases, averaged with macro-F1 on the contested subset: graphene and apoferritin, which each contain all three origins. Development results are:

| Method | Correct | All-case macro-F1 | Contested macro-F1 | Final score |
|---|---:|---:|---:|---:|
| Public rules baseline | 17/30 | 50.0 | 52.4 | 51.2 |
| Current rules with default cutoffs, in-sample | 29/30 | 96.7 | 91.5 | 94.1 |
| Learned thresholds fitted on all dev labels, in-sample | 30/30 | 100.0 | 100.0 | 100.0 |
| Original leave-one-out threshold refit (before step-confidence guard) | 25/30 | 82.2 | 70.9 | 76.6 |
| Refined leave-one-out threshold refit | 30/30 | 100.0 | 100.0 | 100.0 |
| Nested leave-one-out, selecting the step margin on training folds | 30/30 | 100.0 | 100.0 | 100.0 |

The five original leave-one-out errors were all **sample → instrument**: cases 003 (graphene), 009 (Au), 031 (apoferritin), 070 (SrTiO₃), and 085 (apoferritin). The refined margin guard corrected all five, and retained case-021’s weak instrument step because it also had a separate large-unlogged-displacement signal. The nested evaluation selected a cutoff on 29 training cases for each held-out case; it selected 0.4 for 28 folds and 0.6 for two folds. The refined and nested results are 30/30, but their 95% case-bootstrap interval is still 83.3–100.0. With only 30 labels, that interval is wide.

The 30/30 result is a development diagnostic, not a prediction of hidden-test accuracy. Although the nested run excludes each case from its fold-specific threshold selection, the feature and rule design was refined after inspecting the development set, so this remains development-informed and is not an independent benchmark. The challenge’s problem-set notes report the public baseline at 50.2 on hidden test data; our hidden-test score is **unknown** because the organizers’ labels are not available.

The current full-dev-threshold model predicts 19 sample, 21 instrument, and 20 beam cases. Those are model output counts only; they do not show that the hidden test classes are balanced or that the predictions are correct. The tracked CSV is format-checked against the 60 test case IDs by the pipeline’s prediction writer.

## What changed in this update

The five original leave-one-out sample false positives came from small optics/structure-step margins (0.03–0.37 in log-ratio units). The classifier now requires a step to clear a 0.4 margin or to have separate support from a large unlogged registration displacement. This confidence guard prevents one borderline spectral statistic from deciding the class alone. It corrected all five original errors and retained case-021's weak instrument call because the independent displacement cue was also present.

The original leave-one-out result was 25/30 (final score 76.6). With the guard, leave-one-out is 30/30. A nested cutoff-selection run, which selects among 0.20–0.60 using only the other 29 cases for each outer fold, also returned 30/30 (final 100.0). The rule was developed after studying these 30 labels, however, so even the nested number is development-informed and not an independent estimate. The final pipeline fits learned thresholds on all 30 public dev cases before classifying the hidden test images. This changes one test prediction compared with the default thresholds (case-072); its correctness is unknown without test labels.

The colleagues’ notes point out that case-073 has saturated detector pixels, while ordinary “bright pixel” logic can confuse specimen structure with an artifact. The implementation now recognizes exact full-scale values from the unnormalized frames, checks whether the same coordinates recur, includes those pixels in the repair mask, and gives this evidence its own instrument reason and onset. On case-073 the new feature records 12 repeated saturated coordinates in two frames and places onset at frame 3. The case was already classified as instrument by the previous residual-based rule; the new path makes the diagnosis more specific and prevents clipping from contaminating spectral features.

The pipeline now writes the official-format submission to the tracked `submission/predictions.csv` in addition to local diagnostics under ignored `outputs/`. Challenge images, labels, intermediate features, and pickle data remain out of Git.

## Independent image check

I found two published, labeled TEM figure sets outside the challenge's 90 simulated images. They document beam-driven morphology changes in the same area and in controlled-dose comparisons. These are independent ground-truth examples for checking whether the report's beam-damage interpretation is physically plausible, but they are published figure panels rather than raw five-frame arrays with stage logs and challenge metadata. They were reviewed as qualitative external checks, **not** fed to the challenge classifier or counted as extra classifier test cases.

### Figure set A: same region before and after intense exposure

![External TEM beam-damage example: Figure 1, fresh-area, difference, and after-exposure panels](https://www.beilstein-journals.org/bjnano/content/figures/2190-4286-6-99-1.png?background=FFFFFF&max-width=1024&scale=2.0)

Gutsch et al. report that sample S1 was imaged at approximately 5.6 C/cm² and again after about ten minutes of intense exposure at approximately 4.5 × 10² C/cm². Their Figure 1 shows nanoparticle growth and new particles; the difference panel highlights the changes. The authors identify this as electron-beam damage. That progressive structural change agrees with the program's beam-evidence design. The specimen (Si nanocrystals in oxide) differs from the challenge families, so this does not verify challenge classifier accuracy. [Source article, Figure 1 and caption](https://www.beilstein-journals.org/bjnano/articles/6/99). The article is open access under CC BY 2.0.

### Figure set B: low-dose versus high-dose controls

![External TEM beam-damage example: Figure 2, low-dose and high-dose silicon oxide controls](https://www.beilstein-journals.org/bjnano/content/figures/2190-4286-6-99-2.png?background=FFFFFF&max-width=1024&scale=2.0)

Figure 2 compares low- and high-dose exposures: the authors report no Si particles after low dose and dense particle formation at high dose. This supports dose-controlled change as evidence for a beam cause, while showing why sample/material context matters. [Source article, Figure 2 and caption](https://www.beilstein-journals.org/bjnano/articles/6/99).

### Additional independent dose-series reference

Xu et al. provide an external UiO-66(Hf) dose-series study with serial HRTEM and electron-diffraction measurements; the authors document dose-dependent structural changes and Bragg-spot fading. Those observations align with the classifier's cumulative-change and lattice-contrast checks. The source images and data are in the paper and supporting information: [paper and figures](https://www.nature.com/articles/s41467-024-55632-w), [DOI](https://doi.org/10.1038/s41467-024-55632-w). This is a literature cross-check, not a direct input-compatible numerical test.

## How to reproduce

From the repository root in PowerShell:

```powershell
python -m pip install -e ".[dev,report]"
python scripts/fetch_challenge_data.py
python scripts/run_pipeline.py
python scripts/validate.py
python scripts/make_report.py
```

`run_pipeline.py` writes extracted features and per-case reasons to `outputs/`, scores only development labels, and refreshes `submission/predictions.csv`. `validate.py` reports development leave-one-out, sensitivity, frame-count, and baseline comparisons. `make_report.py` uses those generated files to rebuild the PDF.

## Limits

- Only 30 labeled examples are available. The step guard fixes all five original leave-one-out misses on this set, but the sample/instrument boundary remains fragile and should be checked on more labeled series.
- No test ground truth was available for scoring. Agreement between different rules on unlabeled test images is not validation.
- The external images are published, annotated figure panels rather than raw challenge-format series; they support a qualitative mechanism check and do not establish classifier generalization.
- Some cutoffs are specific to the simulator and to the challenge’s metadata. The apoferritin exposure value is a heuristic borrowed from the reported critical-exposure curve at roughly 10 Å; it is not a universal dose threshold for every protein or microscope.
- Simulated detector clipping and blur do not cover all real microscope failure modes. Before using the method on experimental data, thresholds and artifacts need validation against labeled microscope series.

## References

- [TEM-view Hackathon 2026, Challenge 05 — Sample, Instrument, Beam](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/main/challenges/05-sample-instrument-beam)
- Grant & Grigorieff, “Measuring the optimal exposure for single particle cryo-EM using a 2.6 Å reconstruction of rotavirus VP6,” *eLife* 4:e06980 (2015), [doi:10.7554/eLife.06980](https://doi.org/10.7554/eLife.06980).
- Meyer et al., “Accurate measurement of electron beam induced displacement cross sections for single-layer graphene,” *Physical Review Letters* 108, 196102 (2012), [doi:10.1103/PhysRevLett.108.196102](https://doi.org/10.1103/PhysRevLett.108.196102).
- Gutsch et al., “Observing morphology of single-layered embedded silicon nanocrystals by using temperature-stable TEM membranes,” *Beilstein Journal of Nanotechnology* 6, 90–99 (2015), [article and figures](https://www.beilstein-journals.org/bjnano/articles/6/99), CC BY 2.0.
- Xu et al., “Unravelling nonclassical beam damage mechanisms in metal-organic frameworks by low-dose electron microscopy,” *Nature Communications* 16, 261 (2025), [article and supporting information](https://doi.org/10.1038/s41467-024-55632-w).
