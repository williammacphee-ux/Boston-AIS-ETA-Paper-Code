#!/usr/bin/env python3
"""Fit the expanded development candidate through June 2026."""
import argparse
import csv
import json
from collections import Counter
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


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def number(value):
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", default="data/processed/features_training_2022_2026_jun.csv")
    ap.add_argument("--arrivals", default="reports/arrivals_training_2022_2026_jun_audited.csv")
    ap.add_argument("--model-out", default="models/boston_eta_hgb_development_through_2026-06.joblib")
    ap.add_argument("--summary-out", default="reports/expanded_candidate_training_summary.json")
    args = ap.parse_args()
    statuses = {r["voyage_id"]: r["prearrival_heading_status"] for r in read(args.arrivals)}
    rows = [r for r in read(args.features) if statuses.get(r["voyage_id"]) == STRONG]
    counts = Counter(r["voyage_id"] for r in rows)
    X = np.asarray([[number(r[k]) for k in FEATURES] for r in rows], dtype=float)
    y = np.asarray([float(r["hours_left"]) for r in rows], dtype=float)
    weights = np.asarray([1 / counts[r["voyage_id"]] for r in rows], dtype=float)
    model = HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
        min_samples_leaf=40, l2_regularization=10.0, random_state=42,
    )
    model.fit(X, y, sample_weight=weights)
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model, "features": FEATURES,
        "artifact_status": "development candidate; not a final tested model",
        "training_period": "2022-01-01 through 2026-06-30",
        "strong_training_arrivals": len(counts), "strong_training_snapshots": len(rows),
        "route_features_used": False,
        "model_settings": {"max_iter": 150, "learning_rate": 0.08, "max_leaf_nodes": 15,
                           "min_samples_leaf": 40, "l2_regularization": 10.0, "random_state": 42},
        "training_weights": "Each strong-label voyage sums to weight 1 across its snapshots.",
        "previous_q4_2025_period_in_training": True,
        "reserved_new_test_period": "2026-07-01 through 2026-09-30; not present in this training archive",
    }, args.model_out)
    summary = {
        "model_out": args.model_out, "training_arrivals": len(counts),
        "training_snapshots": len(rows), "weak_arrivals_excluded": len(statuses) - sum(v == STRONG for v in statuses.values()),
        "training_start": min(r["arrival_utc"][:10] for r in rows),
        "training_end": max(r["arrival_utc"][:10] for r in rows),
        "features": FEATURES,
        "model_settings": {"max_iter": 150, "learning_rate": 0.08, "max_leaf_nodes": 15,
                           "min_samples_leaf": 40, "l2_regularization": 10.0, "random_state": 42},
        "artifact_status": "development candidate only; requires validation on a fresh later holdout",
        "reserved_test_period": "2026-07-01 through 2026-09-30",
    }
    Path(args.summary_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
