#!/usr/bin/env python3
"""Fit the frozen core model on historical data and score Q4 2025 once."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

STRONG = "direction_confirmed_by_course_and_track"
FEATURES = [
    "lat", "lon", "sog", "cog", "ping_age_min", "dist_straight_nm", "eta_base_h",
    "length", "width", "draft", "sog_avg_1h", "sog_avg_3h", "sog_change_1h",
    "sog_track_1h", "closing_speed_kn", "min_stopped_6h", "stopped_offshore",
]
BANDS = [(0, 6, "0-6"), (6, 12, "6-12"), (12, 18, "12-18"), (18, 31, "18-30")]


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def numeric(value):
    if value in (None, ""):
        return np.nan
    if value == "True":
        return 1.0
    if value == "False":
        return 0.0
    try:
        return float(value)
    except (ValueError, TypeError):
        return np.nan


def voyage_cluster_stats(records, model):
    per_voyage = defaultdict(list)
    for r in records:
        err = r[model + "_error_h"]
        if np.isfinite(err):
            per_voyage[r["voyage_id"]].append(float(err))
    if not per_voyage:
        return {"snapshots": 0, "voyages": 0, "snapshot_mae_hours": None,
                "voyage_average_mae_hours": None, "voyage_average_mae_95ci_hours": None,
                "voyage_average_bias_hours": None}
    errors = [e for vals in per_voyage.values() for e in vals]
    voyage_mae = np.array([np.mean(np.abs(v)) for v in per_voyage.values()])
    voyage_bias = np.array([np.mean(v) for v in per_voyage.values()])
    rng = np.random.default_rng(20261209)
    if len(voyage_mae) > 1:
        samples = rng.integers(0, len(voyage_mae), size=(5000, len(voyage_mae)))
        boot = voyage_mae[samples].mean(axis=1)
        ci = [round(float(np.quantile(boot, 0.025)), 3), round(float(np.quantile(boot, 0.975)), 3)]
    else:
        ci = None
    return {
        "snapshots": len(errors), "voyages": len(per_voyage),
        "snapshot_mae_hours": round(float(np.mean(np.abs(errors))), 3),
        "snapshot_median_absolute_error_hours": round(float(np.median(np.abs(errors))), 3),
        "snapshot_mean_bias_hours": round(float(np.mean(errors)), 3),
        "voyage_average_mae_hours": round(float(voyage_mae.mean()), 3),
        "voyage_average_mae_95ci_hours": ci,
        "voyage_average_bias_hours": round(float(voyage_bias.mean()), 3),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-features", default="data/processed/features_historical_all_vessels.csv")
    ap.add_argument("--train-arrivals", default="reports/arrivals_official_historical_all_vessels_audited.csv")
    ap.add_argument("--test-features", default="data/processed/features_q4_2025_frozen.csv")
    ap.add_argument("--test-arrivals", default="reports/arrivals_q4_2025_audited_frozen.csv")
    ap.add_argument("--out", default="reports/q4_2025_frozen_model_metrics.json")
    ap.add_argument("--report", default="reports/q4_2025_frozen_model_metrics.md")
    ap.add_argument("--cases", default="reports/q4_2025_frozen_model_cases.csv")
    ap.add_argument("--model-out", default="models/boston_eta_hgb_frozen_2025-09.joblib")
    args = ap.parse_args()

    train_status = {r["voyage_id"]: r["prearrival_heading_status"] for r in read(args.train_arrivals)}
    train = [r for r in read(args.train_features)
             if train_status.get(r["voyage_id"]) == STRONG and r["arrival_utc"][:10] <= "2025-09-30"]
    test_status = {r["voyage_id"]: r["prearrival_heading_status"] for r in read(args.test_arrivals)}
    test_candidates = read(args.test_features)
    test = [r for r in test_candidates if test_status.get(r["voyage_id"]) == STRONG]
    if not train or not test:
        raise RuntimeError(f"Need train and strong Q4 test rows; got train={len(train)}, test={len(test)}")

    voyage_counts = Counter(r["voyage_id"] for r in train)
    weights = np.asarray([1 / voyage_counts[r["voyage_id"]] for r in train])
    X = np.asarray([[numeric(r[k]) for k in FEATURES] for r in train], dtype=float)
    y = np.asarray([float(r["hours_left"]) for r in train], dtype=float)
    model = HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
        min_samples_leaf=40, l2_regularization=10.0, random_state=42,
    )
    model.fit(X, y, sample_weight=weights)
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "training_cutoff": "2025-09-30",
                 "route_features_used": False}, args.model_out)
    Xt = np.asarray([[numeric(r[k]) for k in FEATURES] for r in test], dtype=float)
    predictions = model.predict(Xt)
    cases = []
    for r, pred in zip(test, predictions):
        actual = float(r["hours_left"])
        base = numeric(r["eta_base_h"])
        cases.append({
            "voyage_id": r["voyage_id"], "mmsi": r["mmsi"], "arrival_utc": r["arrival_utc"],
            "snap_time": r["snap_time"], "actual_hours_left": round(actual, 4),
            "distance_speed_baseline_error_h": round(float(base - actual), 4) if np.isfinite(base) else "",
            "frozen_hist_gradient_boosting_error_h": round(float(pred - actual), 4),
        })

    models = {"distance_speed_baseline": {}, "frozen_hist_gradient_boosting": {}}
    for name in models:
        models[name]["overall"] = voyage_cluster_stats(cases, name)
        models[name]["by_actual_lead_band"] = {}
        for low, high, band in BANDS:
            group = [r for r in cases if (low < r["actual_hours_left"] <= high if low else 0 < r["actual_hours_left"] <= high)]
            models[name]["by_actual_lead_band"][band] = voyage_cluster_stats(group, name)

    q4_counts = Counter(test_status.values())
    payload = {
        "status": "final_holdout_scored_once",
        "test_period": "2025-10-01 through 2025-12-31",
        "candidate_arrivals": len(test_status), "candidate_direction_status_counts": dict(q4_counts),
        "strong_label_test_arrivals": len({r["voyage_id"] for r in test}),
        "training_strong_arrivals": len({r["voyage_id"] for r in train}),
        "training_snapshots": len(train), "test_strong_snapshots": len(test),
        "test_scored_voyages": len({r["voyage_id"] for r in test}),
        "features": FEATURES,
        "model_settings": {"class": "HistGradientBoostingRegressor", "max_iter": 150,
                           "learning_rate": 0.08, "max_leaf_nodes": 15, "min_samples_leaf": 40,
                           "l2_regularization": 10.0, "random_state": 42,
                           "sample_weight": "Each training voyage sums to weight 1 across its snapshots."},
        "route_features_used": False, "q4_used_for_tuning": False,
        "serialized_model": args.model_out,
        "scoring_method": "Every eligible Q4 snapshot on strong-label arrivals is scored once; actual lead time is used only to group predictions after scoring.",
        "models": models,
        "case_predictions_csv": args.cases,
        "limits": ["AIS crossing labels are provisional and Q4 arrivals with weak direction evidence are excluded.",
                   "24-hour coverage is sparse; interpret the longest lead band cautiously.",
                   "This is the held-out Q4 period and must not be used for further model tuning."],
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    Path(args.cases).parent.mkdir(parents=True, exist_ok=True)
    with open(args.cases, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cases[0]))
        w.writeheader(); w.writerows(cases)

    lines = ["# Frozen Q4 2025 final holdout", "",
             f"The frozen model was fit on {payload['training_strong_arrivals']} strongly supported historical arrivals through September 2025 and scored once on {payload['test_scored_voyages']} strong-label Q4 voyages ({len(test)} snapshots). The five weak/flagged Q4 candidates were excluded. No Q4 rows were used to tune the model.", "",
             "All eligible snapshots were scored, then grouped by actual remaining time. Error intervals bootstrap voyages, not individual correlated snapshots.", "",
             "| Lead band | Baseline voyage-average MAE (95% CI) | Frozen model voyage-average MAE (95% CI) | Model snapshot MAE |", "|---:|---:|---:|---:|"]
    for _, _, band in BANDS:
        b = models["distance_speed_baseline"]["by_actual_lead_band"][band]
        m = models["frozen_hist_gradient_boosting"]["by_actual_lead_band"][band]
        bci = "—" if not b["voyage_average_mae_95ci_hours"] else f"{b['voyage_average_mae_95ci_hours'][0]}–{b['voyage_average_mae_95ci_hours'][1]}"
        mci = "—" if not m["voyage_average_mae_95ci_hours"] else f"{m['voyage_average_mae_95ci_hours'][0]}–{m['voyage_average_mae_95ci_hours'][1]}"
        lines.append(f"| {band} h | {b['voyage_average_mae_hours']} h, {b['voyages']} voyages ({bci}) | {m['voyage_average_mae_hours']} h, {m['voyages']} voyages ({mci}) | {m['snapshot_mae_hours']} h, {m['snapshots']} snapshots |")
    lines += ["", "## Overall", "", "| Model | Voyages | Snapshots | Snapshot MAE | Voyage-average MAE (95% CI) | Snapshot bias |", "|---|---:|---:|---:|---:|---:|"]
    for label, name in (("Distance/speed baseline", "distance_speed_baseline"), ("Frozen gradient boosting", "frozen_hist_gradient_boosting")):
        x = models[name]["overall"]
        ci = "—" if not x["voyage_average_mae_95ci_hours"] else f"{x['voyage_average_mae_95ci_hours'][0]}–{x['voyage_average_mae_95ci_hours'][1]} h"
        lines.append(f"| {label} | {x['voyages']} | {x['snapshots']} | {x['snapshot_mae_hours']} h | {x['voyage_average_mae_hours']} h ({ci}) | {x['snapshot_mean_bias_hours']} h |")
    lines += ["", "Horizon-band confidence intervals bootstrap voyages, not individual correlated snapshots. Full metrics and per-snapshot errors are in the JSON and CSV files. Q4 results are final holdout results and are not for further tuning.", ""]
    Path(args.report).write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"training_strong_arrivals": payload["training_strong_arrivals"],
                      "test_direction_status": payload["candidate_direction_status_counts"],
                      "test_strong_arrivals": payload["test_scored_voyages"],
                      "models": models}, indent=2))


if __name__ == "__main__":
    main()
