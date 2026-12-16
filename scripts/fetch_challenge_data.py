"""Download the public Problem 1.10 inputs (and the public baseline/scorer) into data/raw/ using the stdlib."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from urllib.request import urlopen


CHALLENGE_URL = (
    "https://raw.githubusercontent.com/Advanced-EM/TEM-view-hackathon-2026/"
    "main/challenges/05-sample-instrument-beam/"
)
BASE_URL = CHALLENGE_URL + "data/"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def fetch(relative_path: str, destination: Path, *, force: bool, base: str = BASE_URL) -> None:
    if destination.exists() and not force:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = base + relative_path
    with urlopen(url, timeout=60) as response:
        destination.write_bytes(response.read())
    print(f"Downloaded {relative_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--force", action="store_true", help="replace already downloaded files")
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()

    fetch("cases.csv", data_dir / "cases.csv", force=args.force)
    fetch("dev_labels.csv", data_dir / "dev_labels.csv", force=args.force)
    # the public baseline and scorer, used for comparison only (scripts/validate.py)
    for name in ("baseline.py", "score_origin.py"):
        fetch(name, data_dir / "reference" / name, force=args.force, base=CHALLENGE_URL)

    with (data_dir / "cases.csv").open("r", newline="", encoding="utf-8") as handle:
        rows = csv.DictReader(handle)
        for row in rows:
            rel = row["file"]
            destination = (data_dir / rel).resolve()
            if not destination.is_relative_to(data_dir):
                raise ValueError(f"Unsafe path in challenge manifest: {rel}")
            fetch(rel, destination, force=args.force)


if __name__ == "__main__":
    main()

