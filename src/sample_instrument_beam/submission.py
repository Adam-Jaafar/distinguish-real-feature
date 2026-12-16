"""Validate and write the challenge's ``case,origin`` prediction format."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping, Sequence


VALID_ORIGINS = {"sample", "instrument", "beam"}


def write_predictions(
    test_case_ids: Sequence[str], predictions: Mapping[str, str], output_path: str | Path
) -> None:
    """Write one valid prediction for every test case, in manifest order."""
    expected = set(test_case_ids)
    supplied = set(predictions)
    if expected != supplied:
        missing = sorted(expected - supplied)
        extra = sorted(supplied - expected)
        raise ValueError(f"Prediction IDs do not match test cases; missing={missing}, extra={extra}")

    invalid = {case: label for case, label in predictions.items() if label not in VALID_ORIGINS}
    if invalid:
        raise ValueError(f"Invalid origin labels: {invalid}")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "origin"])
        writer.writerows((case, predictions[case]) for case in test_case_ids)

