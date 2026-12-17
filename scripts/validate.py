"""Honest statistics for the report: leave-one-out, threshold sensitivity, frame count, baseline, bootstrap.

    python scripts/validate.py --data-dir data/raw --out-dir outputs [--baseline data/raw/reference/baseline.py]

Needs ``outputs/features.csv`` from ``run_pipeline.py``. Only the 30 dev labels are used; test cases are
classified but never scored.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sample_instrument_beam.classify import (  # noqa: E402
    DEFAULT_THRESHOLDS,
    LEARNED,
    STEP_MIN_MARGIN,
    classify,
    fit_thresholds,
)
from sample_instrument_beam.dataset import load_dev_labels, load_manifest  # noqa: E402
from sample_instrument_beam.evaluate import bootstrap_score, challenge_score, confusion, per_class  # noqa: E402
from sample_instrument_beam.features import extract, load_case  # noqa: E402


def score_block(df: pd.DataFrame, col: str) -> dict:
    dev = df[df.split == "dev"]
    truth, pred, spec = list(dev.label), list(dev[col]), list(dev.specimen)
    lo, hi = bootstrap_score(truth, pred, spec)
    return {
        "score": challenge_score(truth, pred, spec),
        "accuracy": round(float(np.mean([t == p for t, p in zip(truth, pred)])), 3),
        "correct": int(sum(t == p for t, p in zip(truth, pred))),
        "bootstrap95_final": [round(lo, 1), round(hi, 1)],
        "confusion": confusion(truth, pred).tolist(),
        "per_class": per_class(truth, pred),
    }


def step_cutoff_cv(records: list[dict], dev_idx: list[int]) -> dict:
    """Nested LOO diagnostic for the weak optics/structure-step confidence floor.

    Each outer held-out case is excluded from both threshold fitting and cutoff selection. Within the other
    29 cases, an inner LOO selects the cutoff by the official score. The rule set itself is fixed and remains
    development-informed, so this is a diagnostic of threshold selection, not a fully independent benchmark.
    """
    candidates = (0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60)
    rows = []
    for held in dev_idx:
        training = [j for j in dev_idx if j != held]
        candidate_scores = []
        for cutoff in candidates:
            truth, pred, specimens = [], [], []
            for inner_held in training:
                inner_train = [j for j in training if j != inner_held]
                t = fit_thresholds([records[j] for j in inner_train])
                d = classify(records[inner_held], t, step_min_margin=cutoff)
                truth.append(records[inner_held]["label"])
                pred.append(d.origin)
                specimens.append(records[inner_held]["specimen"])
            candidate_scores.append(challenge_score(truth, pred, specimens)["final"])

        best_score = max(candidate_scores)
        tied = [i for i, score in enumerate(candidate_scores) if score == best_score]
        # Keep tie-breaking stable and centered on the selected full-dev operating point.
        selected = min(tied, key=lambda i: (abs(candidates[i] - STEP_MIN_MARGIN), candidates[i]))
        cutoff = candidates[selected]
        t = fit_thresholds([records[j] for j in training])
        decision = classify(records[held], t, step_min_margin=cutoff)
        rows.append({
            "case": records[held]["case"],
            "specimen": records[held]["specimen"],
            "truth": records[held]["label"],
            "prediction": decision.origin,
            "step_margin_cutoff": cutoff,
        })

    truth = [r["truth"] for r in rows]
    pred = [r["prediction"] for r in rows]
    specimens = [r["specimen"] for r in rows]
    return {
        **score_block(pd.DataFrame({"split": ["dev"] * len(rows), "label": truth, "pred": pred,
                                   "specimen": specimens}), "pred"),
        "selected_cutoff_counts": pd.Series([r["step_margin_cutoff"] for r in rows]).value_counts().sort_index().to_dict(),
        "mistakes": [r for r in rows if r["truth"] != r["prediction"]],
        "predictions": rows,
    }


def load_baseline(path: Path):
    spec = importlib.util.spec_from_file_location("official_baseline", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--baseline", type=Path, default=PROJECT_ROOT / "data" / "raw" / "reference" / "baseline.py")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    df = pd.read_csv(args.out_dir / "features.csv")
    df["label"] = df["label"].fillna("")
    records = df.to_dict("records")
    dev_idx = [i for i, r in enumerate(records) if r["split"] == "dev"]
    out: dict = {}

    # 1. thresholds re-derived from all dev cases vs the hand-set defaults
    fitted = fit_thresholds([records[i] for i in dev_idx])
    out["thresholds"] = {k: {"default": DEFAULT_THRESHOLDS[k], "fitted_all_dev": round(fitted[k], 4)} for k in LEARNED}
    df["pred_default"] = [classify(r).origin for r in records]
    df["pred_fitted"] = [classify(r, fitted).origin for r in records]
    out["default_in_sample"] = score_block(df, "pred_default")
    out["fitted_in_sample"] = score_block(df, "pred_fitted")
    test = df[df.split == "test"]
    out["test_changed_default_vs_fitted"] = test.loc[test.pred_default != test.pred_fitted, "case"].tolist()

    # 2. Original leave-one-out (no new confidence guard), then refined threshold refits.
    original_loo = []
    loo = []
    for i in dev_idx:
        t = fit_thresholds([records[j] for j in dev_idx if j != i])
        original_loo.append(classify(records[i], t, step_min_margin=0.0,
                                     weak_step_drift_corroboration=False).origin)
        loo.append(classify(records[i], t).origin)
    df["pred_loo_original"] = ""
    df.loc[dev_idx, "pred_loo_original"] = original_loo
    out["loo_original"] = score_block(df, "pred_loo_original")
    df["pred_loo"] = ""
    df.loc[dev_idx, "pred_loo"] = loo
    out["loo"] = score_block(df, "pred_loo")
    out["loo_mistakes"] = df.loc[(df.split == "dev") & (df.pred_loo != df.label),
                                 ["case", "specimen", "label", "pred_loo"]].to_dict("records")
    out["step_guard_corrections"] = df.loc[
        (df.split == "dev") & (df.pred_loo_original != df.label) & (df.pred_loo == df.label),
        ["case", "specimen", "label", "pred_loo_original", "pred_loo"],
    ].to_dict("records")
    out["step_margin_cutoff"] = STEP_MIN_MARGIN
    out["nested_step_cutoff_loo"] = step_cutoff_cv(records, dev_idx)

    # 3. ablations
    for name, kw in {"no_dose_prior": dict(use_dose_prior=False),
                     "no_priors": dict(use_dose_prior=False, use_material_prior=False)}.items():
        df[f"pred_{name}"] = [classify(r, **kw).origin for r in records]
        out[name] = score_block(df, f"pred_{name}")
        out[name]["test_counts"] = df[df.split == "test"][f"pred_{name}"].value_counts().to_dict()

    # 4. sensitivity: scale one learned threshold at a time
    sens = []
    base_test = df[df.split == "test"].pred_default.tolist()
    for key in LEARNED:
        for factor in (0.5, 0.75, 1.33, 2.0):
            t = dict(DEFAULT_THRESHOLDS)
            t[key] = DEFAULT_THRESHOLDS[key] * factor
            pred = [classify(r, t).origin for r in records]
            dev_ok = sum(pred[i] == records[i]["label"] for i in dev_idx)
            test_changed = sum(p != b for p, b in zip([pred[i] for i, r in enumerate(records) if r["split"] == "test"],
                                                      base_test))
            sens.append({"threshold": key, "factor": factor, "dev_correct": int(dev_ok), "test_changed": int(test_changed)})
    out["sensitivity"] = sens

    # 5. how many frames decide a case
    rows = load_manifest(args.data_dir)
    labels = load_dev_labels(args.data_dir)
    frames_study = {}
    per_frame_preds = {}
    for n in (2, 3, 4, 5):
        feats = []
        for row in rows:
            f = extract(load_case(args.data_dir, row), n_frames=n)["features"]
            f["split"], f["label"] = row["split"], labels.get(row["case"], "")
            feats.append(f)
        fd = pd.DataFrame(feats)
        fd["pred"] = [classify(r).origin for r in fd.to_dict("records")]
        fd["pred_no_dose"] = [classify(r, use_dose_prior=False).origin for r in fd.to_dict("records")]
        frames_study[n] = {"full": score_block(fd, "pred"), "no_dose_prior": score_block(fd, "pred_no_dose")}
        per_frame_preds[n] = dict(zip(fd.case, fd.pred))
    out["frames"] = frames_study
    final = per_frame_preds[5]
    out["frames_test_agreement_with_5"] = {
        n: round(float(np.mean([per_frame_preds[n][c] == final[c] for c in test.case])), 3) for n in (2, 3, 4)}

    # 6. official public baseline on the same cases
    if args.baseline.exists():
        bl = load_baseline(args.baseline)
        preds = {}
        for row in rows:
            d = np.load(args.data_dir / row["file"], allow_pickle=False)
            preds[row["case"]] = bl.classify(bl.features(d["frames"], d["stage_nm"], float(row["pixel_A"])))
        df["pred_baseline"] = df.case.map(preds)
        out["baseline"] = score_block(df, "pred_baseline")
        t2 = df[df.split == "test"]
        out["baseline"]["test_counts"] = t2.pred_baseline.value_counts().to_dict()
        out["baseline"]["test_agreement_with_ours"] = round(float((t2.pred_baseline == t2.pred_default).mean()), 3)

    df.to_csv(args.out_dir / "validation_predictions.csv", index=False)
    with open(args.out_dir / "validation.json", "w") as fh:
        json.dump(out, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    def line(name):
        b = out[name]
        return f"{name:18s} {b['score']}  correct {b['correct']}/30  CI95(final) {b['bootstrap95_final']}"

    for name in ("default_in_sample", "fitted_in_sample", "loo_original", "loo", "no_dose_prior", "no_priors", "baseline"):
        if name in out:
            print(line(name))
    print("LOO mistakes:", out["loo_mistakes"])
    nested = out["nested_step_cutoff_loo"]
    print(f"nested step-cutoff LOO: {nested['score']} correct {nested['correct']}/30; "
          f"mistakes={nested['mistakes']}; cutoff counts={nested['selected_cutoff_counts']}")
    print("test changed default->fitted:", out["test_changed_default_vs_fitted"])
    for n, v in frames_study.items():
        print(f"frames={n}: full {v['full']['score']} ({v['full']['correct']}/30), "
              f"no-dose {v['no_dose_prior']['score']} ({v['no_dose_prior']['correct']}/30)")
    print("test agreement with 5-frame decisions:", out["frames_test_agreement_with_5"])
    print(pd.DataFrame(out["thresholds"]).T.to_string())


if __name__ == "__main__":
    main()
