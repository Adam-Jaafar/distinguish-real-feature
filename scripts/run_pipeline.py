"""Extract evidence for every series, classify, score the 30 dev cases and write test predictions.

    python scripts/run_pipeline.py --data-dir data/raw --out-dir outputs

Outputs: local diagnostics under ``outputs/`` (ignored by Git) and the official-format test submission at
``submission/predictions.csv`` (tracked so the deliverable is reviewable and ready to upload).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sample_instrument_beam.classify import classify, fit_thresholds  # noqa: E402
from sample_instrument_beam.dataset import load_dev_labels, load_manifest  # noqa: E402
from sample_instrument_beam.evaluate import challenge_score, confusion, per_class  # noqa: E402
from sample_instrument_beam.features import extract, load_case  # noqa: E402
from sample_instrument_beam.submission import write_predictions  # noqa: E402

VARIANTS = {
    "full": dict(use_material_prior=True, use_dose_prior=True),
    "no_dose_prior": dict(use_material_prior=True, use_dose_prior=False),
    "image_only": dict(use_material_prior=False, use_dose_prior=False),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_manifest(args.data_dir)
    labels = load_dev_labels(args.data_dir)
    feats, details = [], {}
    t0 = time.time()
    for row in rows:
        result = extract(load_case(args.data_dir, row))
        f = result["features"]
        f["split"] = row["split"]
        f["label"] = labels.get(row["case"], "")
        feats.append(f)
        details[row["case"]] = result["detail"]
    elapsed = time.time() - t0
    df = pd.DataFrame(feats)
    df.to_csv(args.out_dir / "features.csv", index=False)
    with open(args.out_dir / "details.pkl", "wb") as fh:
        pickle.dump(details, fh)

    # Fit only the learned evidence cutoffs on public dev labels. The 60 test labels are never read.
    fitted_thresholds = fit_thresholds(df[df.split == "dev"].to_dict("records"))
    metrics = {"extract_seconds": round(elapsed, 1), "fitted_thresholds": fitted_thresholds}
    for name, kw in VARIANTS.items():
        dec = [classify(r, fitted_thresholds, **kw) for r in df.to_dict("records")]
        df[f"pred_{name}"] = [d.origin for d in dec]
        df[f"reason_{name}"] = [d.reason for d in dec]
        df[f"margin_{name}"] = [round(d.margin, 3) for d in dec]
        df[f"confidence_{name}"] = [d.confidence for d in dec]
        df[f"onset_{name}"] = [d.onset for d in dec]
        df[f"kind_{name}"] = [d.kind for d in dec]
        df[f"notes_{name}"] = ["; ".join(d.notes) for d in dec]
        dev = df[df.split == "dev"]
        truth, pred, spec = list(dev.label), list(dev[f"pred_{name}"]), list(dev.specimen)
        metrics[name] = {
            "dev_score": challenge_score(truth, pred, spec),
            "dev_accuracy": round(sum(t == p for t, p in zip(truth, pred)) / len(truth), 3),
            "dev_confusion": confusion(truth, pred).tolist(),
            "dev_per_class": per_class(truth, pred),
            "test_prediction_counts": df[df.split == "test"][f"pred_{name}"].value_counts().to_dict(),
        }

    df.to_csv(args.out_dir / "decisions.csv", index=False)
    test = df[df.split == "test"]
    predictions = dict(zip(test.case, test.pred_full))
    write_predictions(list(test.case), predictions, args.out_dir / "predictions.csv")
    write_predictions(list(test.case), predictions, PROJECT_ROOT / "submission" / "predictions.csv")
    with open(args.out_dir / "dev_metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)

    for name in VARIANTS:
        m = metrics[name]
        print(f"[{name}] dev {m['dev_score']}  accuracy {m['dev_accuracy']}  test counts {m['test_prediction_counts']}")
    wrong = df[(df.split == "dev") & (df.label != df.pred_full)]
    if len(wrong):
        print("dev mistakes (full):")
        print(wrong[["case", "specimen", "label", "pred_full", "reason_full", "margin_full"]].to_string(index=False))


if __name__ == "__main__":
    main()
