#!/usr/bin/env python3
"""Evaluate every validation snapshot, then summarize error by actual lead-time band."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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


def number(value):
    if value in (None, ""):
        return np.nan
    if value == "True":
        return 1.0
    if value == "False":
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def summarize(records, error_key):
    records = [r for r in records if np.isfinite(r[error_key])]
    errors = np.asarray([r[error_key] for r in records], dtype=float)
    voyage_abs = defaultdict(list)
    voyage_signed = defaultdict(list)
    for r in records:
        voyage_abs[r["voyage_id"]].append(abs(r[error_key]))
        voyage_signed[r["voyage_id"]].append(r[error_key])
    per_voyage_mae = [np.mean(v) for v in voyage_abs.values()]
    per_voyage_bias = [np.mean(v) for v in voyage_signed.values()]
    return {
        "snapshots": int(len(records)), "voyages": int(len(voyage_abs)),
        "snapshot_mae_hours": round(float(np.mean(np.abs(errors))), 3),
        "snapshot_median_absolute_error_hours": round(float(np.median(np.abs(errors))), 3),
        "snapshot_mean_bias_hours": round(float(np.mean(errors)), 3),
        "voyage_average_mae_hours": round(float(np.mean(per_voyage_mae)), 3),
        "voyage_average_bias_hours": round(float(np.mean(per_voyage_bias)), 3),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", default="data/processed/features_historical_all_vessels.csv")
    ap.add_argument("--arrivals", default="reports/arrivals_official_historical_all_vessels_audited.csv")
    ap.add_argument("--out", default="reports/walk_forward_all_snapshots_all_vessels.json")
    ap.add_argument("--report", default="reports/walk_forward_all_snapshots_all_vessels.md")
    ap.add_argument("--cases-out", default="reports/walk_forward_all_snapshots_cases_all_vessels.csv")
    ap.add_argument("--validation-start", default="2024-01", help="First arrival month eligible for validation; earlier rows are training only")
    ap.add_argument("--validation-end", default="2025-08", help="Last arrival month eligible for validation")
    args = ap.parse_args()

    quality = {r["voyage_id"]: r["prearrival_heading_status"] for r in read(args.arrivals)}
    rows = []
    for r in read(args.features):
        if quality.get(r["voyage_id"]) != STRONG:
            continue
        lead = float(r["hours_left"])
        if not 0 < lead <= 30:
            continue
        rows.append({
            "voyage_id": r["voyage_id"], "mmsi": r["mmsi"], "month": r["arrival_utc"][:7],
            "snap_time": r["snap_time"], "arrival_utc": r["arrival_utc"], "hours_left": lead,
            "eta_base_h": number(r["eta_base_h"]), "x": [number(r[k]) for k in FEATURES],
        })
    months = sorted({r["month"] for r in rows if args.validation_start <= r["month"] <= args.validation_end})
    scored, fold_summaries = [], []
    for month in months:
        train = [r for r in rows if r["month"] < month]
        valid = [r for r in rows if r["month"] == month]
        if not train or not valid:
            continue
        counts = Counter(r["voyage_id"] for r in train)
        weights = np.asarray([1 / counts[r["voyage_id"]] for r in train])
        X = np.asarray([r["x"] for r in train], dtype=float)
        y = np.asarray([r["hours_left"] for r in train], dtype=float)
        ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
        ridge.fit(X, y, ridge__sample_weight=weights)
        hgb = HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
            min_samples_leaf=40, l2_regularization=10.0, random_state=42,
        )
        hgb.fit(X, y, sample_weight=weights)
        Xv = np.asarray([r["x"] for r in valid], dtype=float)
        ridge_pred, hgb_pred = ridge.predict(Xv), hgb.predict(Xv)
        fold_summaries.append({
            "validation_month": month, "training_voyages": len(counts), "training_snapshots": len(train),
            "validation_voyages": len({r["voyage_id"] for r in valid}), "validation_snapshots": len(valid),
        })
        for i, r in enumerate(valid):
            result = {k: r[k] for k in ("validation_month",) if k in r}
            result.update({"validation_month": month, "voyage_id": r["voyage_id"], "mmsi": r["mmsi"],
                           "snap_time": r["snap_time"], "arrival_utc": r["arrival_utc"],
                           "actual_hours_left": round(r["hours_left"], 4)})
            predictions = {"distance_speed_baseline": r["eta_base_h"],
                           "ridge_core_speed": float(ridge_pred[i]),
                           "hist_gradient_boosting_core_speed": float(hgb_pred[i])}
            for name, pred in predictions.items():
                result[name + "_error_h"] = round(pred - r["hours_left"], 4)
            scored.append(result)

    pooled = {name: {} for name in ("distance_speed_baseline", "ridge_core_speed", "hist_gradient_boosting_core_speed")}
    for lo, hi, label in BANDS:
        band_rows = [r for r in scored if lo < r["actual_hours_left"] <= hi] if lo else [r for r in scored if 0 < r["actual_hours_left"] <= hi]
        for name in pooled:
            pooled[name][label] = summarize(band_rows, name + "_error_h")
    overall = {name: summarize(scored, name + "_error_h") for name in pooled}
    summary = {
        "split_method": "Chronological monthly walk-forward; each fold trains on earlier months only.",
        "evaluation_method": "Every eligible snapshot in each validation month is scored once. Results are grouped by actual lead time only after prediction; no rows are selected by proximity to a target horizon.",
        "features": FEATURES, "route_features_used": False,
        "q4_2025_in_development_validation_folds": any(x["validation_month"].startswith("2025-1") for x in fold_summaries),
        "q4_2025_used_as_training_in_later_folds": any(x["validation_month"] > "2025-12" for x in fold_summaries),
        "label_filter": "Strong course-and-track supported arrivals only.",
        "missing_baseline_predictions": sum(not np.isfinite(r["distance_speed_baseline_error_h"]) for r in scored),
        "overall": overall, "by_actual_lead_band": pooled, "folds": fold_summaries,
        "case_predictions_csv": args.cases_out,
        "limits": ["Snapshots within a voyage are correlated; voyage-average MAE is included alongside snapshot MAE.", "These are development folds, not the final untouched test."],
    }
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    Path(args.cases_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.cases_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(scored[0]) if scored else [])
        writer.writeheader(); writer.writerows(scored)
    lines = ["# Walk-forward ETA accuracy across all snapshots", "",
             "Every eligible validation snapshot is scored once. Actual lead time is used only to group results after predictions. This avoids choosing test rows based on how close the true arrival time is to 6, 12, or 24 hours. Training uses earlier months only, and route features are excluded. Q4 2025 appears in these development folds; it was the prior model's test period and is not a fresh test for the expanded June 2026 candidate.", "",
             "## Snapshot-level MAE by actual lead band", "",
             "| Lead band | Distance/speed MAE (n) | Ridge MAE | Gradient boosting MAE |", "|---:|---:|---:|---:|"]
    for _, _, label in BANDS:
        vals = [pooled[name][label] for name in pooled]
        lines.append(f"| {label} h | {vals[0]['snapshot_mae_hours']} h ({vals[0]['snapshots']}) | {vals[1]['snapshot_mae_hours']} h | {vals[2]['snapshot_mae_hours']} h |")
    lines += ["", "## Overall", "", "| Model | Snapshots | Voyages | Snapshot MAE | Voyage-average MAE |", "|---|---:|---:|---:|---:|"]
    for name, stats in overall.items():
        lines.append(f"| {name.replace('_', ' ')} | {stats['snapshots']} | {stats['voyages']} | {stats['snapshot_mae_hours']} h | {stats['voyage_average_mae_hours']} h |")
    lines += ["", f"Distance/speed baseline was unavailable for {summary['missing_baseline_predictions']} snapshots with missing/invalid baseline ETA. For lead-band comparisons, the table gives baseline MAE and its scored case count in parentheses; model metrics cover every snapshot in that band.", "", "Bias, medians, monthly fold sizes, and per-snapshot errors are in the JSON and CSV outputs. These are development scores. A fresh July–September 2026 holdout is still needed to test the candidate trained through June.", ""]
    Path(args.report).write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"overall": overall, "by_actual_lead_band": pooled}, indent=2))


if __name__ == "__main__":
    main()
