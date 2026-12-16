# Project 1.10 — Sample, Instrument, or Beam?

Workspace for Hackathon 3 Problem 1.10 (Miro card 1.10, Roberto dos Reis, Northwestern University). The existing `sem-defect-hunt` project remains separate and unchanged.

**Report:** [reports/Problem_1.10_report.pdf](reports/Problem_1.10_report.pdf) — method, statistics, figures, and the full table of test predictions with reasons, confidence, kind of artifact and onset frame.

## Goal

For each five-frame TEM series, classify the observed change as:

- `sample`: specimen translation consistent with the logged stage movement;
- `instrument`: microscope or detector behavior such as focus/astigmatism changes, unlogged drift, hot pixels, or detector-column defects;
- `beam`: dose-dependent specimen change, including radiolysis or knock-on damage.

The official challenge set contains 90 simulated series (30 labeled development cases and 60 unlabeled test cases). Each `.npz` contains five `112 × 112` count images acquired 2 seconds apart and the logged `stage_nm` positions. `cases.csv` supplies specimen, voltage, pixel size, dose rate, and count metadata. The labels are balanced; graphene and apoferritin occur in all three classes, so specimen identity alone cannot solve those cases.

The official evaluation is macro-F1 on the 60 test cases, averaged with macro-F1 on the contested specimens. A public rules-based baseline scores 50.2 on that metric. The challenge also values interpretable rules, sample efficiency, uncertainty, and optional damage-onset/artifact reporting.

## Method in one paragraph

An interpretable checklist, applied to every series. It checks four things in order:

1. **Detector:** are there hot pixels or a gain column that stay fixed on the detector while the specimen moves? Each frame is compared with the median of the other frames shifted by the stage log.
2. **Stage:** did the specimen move without a logged stage move? Bragg-suppressed phase correlation is run on all ten frame pairs and solved for one position per frame; the move only counts if those measurements agree with each other.
3. **Beam:** does the change keep accumulating with dose (a "progressive index" above 1.12) and show a damage signature for that material? The physics priors gate this rule: UiO-66 is always beam and Au/Si/SrTiO₃ never are (README). Graphene needs a voltage above the ≈ 86 kV knock-on threshold. Apoferritin needs a dose above the ≈ 14 e/Å² critical exposure.
4. **Optics:** did the optics or structure change in one step? Thon-ring positions, lattice contrast and the similarity of aligned frames are compared on their common field of view.

Otherwise the series is `sample`. Each decision reports a reason, a margin to its threshold (confidence high/medium/low), the kind of artifact and the onset frame. Details: [docs/method_log.md](docs/method_log.md) and the report.

## Results (30 dev labels only; test truth is held by the organizers)

| | dev final score | dev correct |
|---|---|---|
| Public baseline | 51.2 | 17/30 |
| This method, in-sample (thresholds placed while looking at dev) | 100.0 | 30/30 |
| This method, leave-one-out (every learned threshold refitted without the held-out case) | 76.6 | 25/30 |
| Image evidence only (no material or dose prior) | 100.0 | 30/30 |

- **Test predictions:** 20 sample, 20 instrument and 20 beam. The physics priors and image evidence alone give identical predictions on all 60 test cases.
- **Robustness:** scaling any learned threshold by ×0.75–×1.33 changes at most 2 of the 60 test predictions.
- **Frames needed:** with 4 of the 5 frames, decisions match the 5-frame decisions in 95 % of test cases. Most instrument steps occur at frame 3 or 4.

## Setup (Windows / PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,report]"
python scripts/fetch_challenge_data.py     # data + public baseline/scorer into data/raw/
python scripts/run_pipeline.py             # features, decisions, outputs/predictions.csv, dev metrics
python scripts/validate.py                 # leave-one-out, ablations, sensitivity, frame count, baseline
python scripts/make_report.py              # figures + reports/Problem_1.10_report.pdf
python -m pytest
```

Feature extraction for all 90 series takes about 10 s on a laptop CPU (NumPy/SciPy only).

VS Code is configured to use `.venv`. Open this folder with `code .`; the recommended extensions include Anthropic's Claude Code and Microsoft's Python tooling.

## Data

The fetch script downloads the challenge files from the official [TEM-view Hackathon 3 repository](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/main/challenges/05-sample-instrument-beam) into `data/raw/`. It also downloads the public `baseline.py` and `score_origin.py` into `data/raw/reference/`, which are used only for comparison. Raw data are excluded from Git by default. See [data/README.md](data/README.md) for the expected layout and provenance.

No SEM API is needed for this project. The task is based on the supplied TEM-view simulated image series and stage logs.

## Project layout

```text
src/sample_instrument_beam/
  dataset.py      load the manifest, series and dev labels
  imaging.py      Fourier shift, power spectra, Bragg mask, phase correlation
  features.py     detector, stage, pairwise comparison, temporal pattern, damage evidence
  classify.py     ordered rules with thresholds, margins/confidence, threshold refitting
  evaluate.py     official macro-F1 score, confusion, bootstrap
  submission.py   write the case,origin prediction file
scripts/          data download, pipeline, validation, report
tests/            synthetic checks of shift sign, drift recovery, defect detection, scoring
docs/             method log (baseline, evaluation split, reasons for each change)
reports/          the PDF report
data/raw/         downloaded challenge inputs (ignored by Git)
outputs/          features, decisions, predictions, figures (ignored by Git)
```

The team repository is intended to be separate from the earlier SEM work. Add the collaborators from that repository after GitHub access is connected. Choose a license before making this repository public; the challenge asks participants to open-source their own submission code.
