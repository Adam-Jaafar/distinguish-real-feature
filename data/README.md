# Challenge data

Run `python scripts/fetch_challenge_data.py` from the project root. It fetches the public challenge manifest, development labels, and referenced `.npz` series from the official repository into `data/raw/`.

Expected files:

```text
data/raw/cases.csv
data/raw/dev_labels.csv
data/raw/series/case-000.npz
...
data/raw/reference/baseline.py       # public baseline, comparison only
data/raw/reference/score_origin.py   # public scorer, format check only
```

Each series archive contains `frames` and `stage_nm`. The raw directory is ignored by Git so the new project repository does not duplicate the supplied dataset by default.

