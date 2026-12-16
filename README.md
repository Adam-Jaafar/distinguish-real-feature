# Project 1.10 — Sample, Instrument, or Beam?

New, separate workspace for Hackathon 3 Problem 1.10. The existing `sem-defect-hunt` project remains separate and unchanged.

## Goal

For each five-frame TEM series, classify the observed change as:

- `sample`: specimen translation consistent with the logged stage movement;
- `instrument`: microscope or detector behavior such as focus/astigmatism changes, unlogged drift, hot pixels, or detector-column defects;
- `beam`: dose-dependent specimen change, including radiolysis or knock-on damage.

The official challenge set contains 90 simulated series (30 labeled development cases and 60 unlabeled test cases). Each `.npz` contains five `112 × 112` count images acquired 2 seconds apart and the logged `stage_nm` positions. `cases.csv` supplies specimen, voltage, pixel size, dose rate, and count metadata. The labels are balanced; graphene and apoferritin occur in all three classes, so specimen identity alone cannot solve those cases.

The official evaluation is macro-F1 on the 60 test cases, averaged with macro-F1 on the contested specimens. A public rules-based baseline scores 50.2 on that metric. The challenge also values interpretable rules, sample efficiency, uncertainty, and optional damage-onset/artifact reporting.

## Setup (Windows / PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python scripts/fetch_challenge_data.py
```

VS Code is configured to use `.venv`. Open this folder with `code .`; the recommended extensions include Anthropic's Claude Code and Microsoft's Python tooling.

## Data

The fetch script downloads the challenge files from the official [TEM-view Hackathon 3 repository](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/main/challenges/05-sample-instrument-beam) into `data/raw/`. Raw data are excluded from Git by default. See [data/README.md](data/README.md) for the expected layout and provenance.

No SEM API is needed for this project. The task is based on the supplied TEM-view simulated image series and stage logs.

## Project layout

```text
src/sample_instrument_beam/   reusable data and submission helpers
scripts/                      data download and later experiment entry points
data/raw/                     downloaded challenge inputs (ignored by Git)
outputs/                      local predictions and plots (ignored by Git)
```

The team repository is intended to be separate from the earlier SEM work. Add the collaborators from that repository after GitHub access is connected. Choose a license before making this repository public; the challenge asks participants to open-source their own submission code.

