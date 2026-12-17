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
3. A specimen-specific one-step change in Thon rings, lattice power, envelope, or registered image similarity → **instrument**.
4. If none of these conditions fire, the image change follows the logged stage movement → **sample**.

Each prediction also records a reason, the margin `log(evidence / threshold)`, a high/medium/low confidence label, an artifact or damage type, and an estimated onset frame. A sample decision reports the closest alternative rule as a note. The PDF appendix lists each case and its rationale.

## Analysis and current results

The official score is macro-F1 × 100 across the scored cases, averaged with macro-F1 on the contested subset: graphene and apoferritin, which each contain all three origins. Development results are:

| Method | Correct | All-case macro-F1 | Contested macro-F1 | Final score |
|---|---:|---:|---:|---:|
| Public rules baseline | 17/30 | 50.0 | 52.4 | 51.2 |
| Current fixed rules, evaluated on the same development set | 30/30 | 100.0 | 100.0 | 100.0 |
| Leave-one-out threshold refit | 25/30 | 82.2 | 70.9 | 76.6 |

The leave-one-out misses are all **sample → instrument**: cases 003 (graphene), 009 (Au), 031 (apoferritin), 070 (SrTiO₃), and 085 (apoferritin). No held-out instrument or beam cases were missed in that run. The 95% case-bootstrap interval for the leave-one-out final score is 58.9–93.6; the corresponding in-sample interval is 83.3–100.0. With only 30 examples, these intervals are wide.

The in-sample score is not a prediction of test performance: the rules, features, and default thresholds were developed while looking at these same 30 labels. Leave-one-out refits learned thresholds without the held-out label, but it does not undo the earlier feature and rule design on the full development set. Treat 76.6 as a diagnostic of the current method, not a fully independent generalization estimate. The challenge’s problem-set notes report the public baseline at 50.2 on hidden test data; our hidden-test score is **unknown** because the organizers’ labels are not available.

The method predicts 20 cases per origin on the current test input. Those are model output counts only; they do not show that the hidden test classes are balanced or that the predictions are correct. The tracked CSV is format-checked against the 60 test case IDs by the pipeline’s prediction writer.

## What changed in this update

The colleagues’ notes point out that case-073 has saturated detector pixels, while ordinary “bright pixel” logic can confuse specimen structure with an artifact. The implementation now recognizes exact full-scale values from the unnormalized frames, checks whether the same coordinates recur, includes those pixels in the repair mask, and gives this evidence its own instrument reason and onset. On case-073 the new feature records 12 repeated saturated coordinates in two frames and places onset at frame 3. The case was already classified as instrument by the previous residual-based rule; the new path makes the diagnosis more specific and prevents clipping from contaminating spectral features.

The pipeline now writes the official-format submission to the tracked `submission/predictions.csv` in addition to local diagnostics under ignored `outputs/`. Challenge images, labels, intermediate features, and pickle data remain out of Git.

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

- Only 30 labeled examples are available; the five leave-one-out sample false positives show that the sample/instrument boundary is still fragile.
- No test ground truth was available for scoring. Agreement between different rules on unlabeled test images is not validation.
- Some cutoffs are specific to the simulator and to the challenge’s metadata. The apoferritin exposure value is a heuristic borrowed from the reported critical-exposure curve at roughly 10 Å; it is not a universal dose threshold for every protein or microscope.
- Simulated detector clipping and blur do not cover all real microscope failure modes. Before using the method on experimental data, thresholds and artifacts need validation against labeled microscope series.

## References

- [TEM-view Hackathon 2026, Challenge 05 — Sample, Instrument, Beam](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/main/challenges/05-sample-instrument-beam)
- Grant & Grigorieff, “Measuring the optimal exposure for single particle cryo-EM using a 2.6 Å reconstruction of rotavirus VP6,” *eLife* 4:e06980 (2015), [doi:10.7554/eLife.06980](https://doi.org/10.7554/eLife.06980).
- Meyer et al., “Accurate measurement of electron beam induced displacement cross sections for single-layer graphene,” *Physical Review Letters* 108, 196102 (2012), [doi:10.1103/PhysRevLett.108.196102](https://doi.org/10.1103/PhysRevLett.108.196102).
