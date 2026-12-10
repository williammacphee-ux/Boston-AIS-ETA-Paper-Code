#!/usr/bin/env python3
"""Paired voyage-level comparison of walk-forward forecasts before/after adding 2022-23."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MODEL_ERROR = "hist_gradient_boosting_core_speed_error_h"
BANDS = [(0, 6, "0-6"), (6, 12, "6-12"), (12, 18, "12-18"), (18, 31, "18-30")]


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old-cases", default="reports/walk_forward_all_snapshots_cases_all_vessels.csv")
    ap.add_argument("--new-cases", default="reports/walk_forward_all_snapshots_with_2022_2023_cases.csv")
    ap.add_argument("--old-features", default="data/processed/features_historical_all_vessels.csv")
    ap.add_argument("--old-arrivals", default="reports/arrivals_official_historical_all_vessels_audited.csv")
    ap.add_argument("--new-features", default="data/processed/features_historical_2022_2025_all_vessels.csv")
    ap.add_argument("--new-arrivals", default="reports/arrivals_historical_2022_2025_all_vessels_audited.csv")
    ap.add_argument("--out", default="reports/additional_2022_2023_training_comparison.json")
    ap.add_argument("--report", default="reports/additional_2022_2023_training_comparison.md")
    args = ap.parse_args()

    old = read(args.old_cases)
    new = read(args.new_cases)
    key = lambda r: (r["voyage_id"], r["snap_time"])
    old_by = {key(r): r for r in old}
    new_by = {key(r): r for r in new}
    if old_by.keys() != new_by.keys():
        raise ValueError(f"Old and new validation snapshots differ: old={len(old_by)}, new={len(new_by)}")
    paired = []
    for k, a in old_by.items():
        b = new_by[k]
        if a["actual_hours_left"] != b["actual_hours_left"]:
            raise ValueError(f"Actual label mismatch for {k}")
        paired.append({
            "voyage_id": k[0], "snap_time": k[1],
            "actual_hours_left": float(a["actual_hours_left"]),
            "old_error": float(a[MODEL_ERROR]), "new_error": float(b[MODEL_ERROR]),
        })

    result = {}
    rng = np.random.default_rng(20261210)
    for low, high, band in BANDS:
        rows = [r for r in paired if (low < r["actual_hours_left"] <= high if low else 0 < r["actual_hours_left"] <= high)]
        by_voyage = defaultdict(lambda: [[], []])
        for r in rows:
            by_voyage[r["voyage_id"]][0].append(abs(r["old_error"]))
            by_voyage[r["voyage_id"]][1].append(abs(r["new_error"]))
        vids = sorted(by_voyage)
        old_mae = np.asarray([np.mean(by_voyage[v][0]) for v in vids])
        new_mae = np.asarray([np.mean(by_voyage[v][1]) for v in vids])
        diff = new_mae - old_mae
        if len(diff) > 1:
            ix = rng.integers(0, len(diff), size=(5000, len(diff)))
            boot = diff[ix].mean(axis=1)
            ci = [round(float(np.quantile(boot, .025)), 3), round(float(np.quantile(boot, .975)), 3)]
        else:
            ci = None
        old_mean, new_mean = float(old_mae.mean()), float(new_mae.mean())
        result[band] = {
            "validation_voyages": len(vids), "validation_snapshots": len(rows),
            "old_voyage_average_mae_h": round(old_mean, 3),
            "with_2022_2023_voyage_average_mae_h": round(new_mean, 3),
            "change_new_minus_old_h": round(new_mean - old_mean, 3),
            "change_95ci_h_paired_voyage_bootstrap": ci,
            "relative_reduction_percent": round(100 * (old_mean - new_mean) / old_mean, 1) if old_mean else None,
        }

    def strong_snapshots(features_path, arrivals_path):
        statuses = {r["voyage_id"]: r["prearrival_heading_status"] for r in read(arrivals_path)}
        rows = read(features_path)
        return sum(statuses.get(r["voyage_id"]) == "direction_confirmed_by_course_and_track" for r in rows)

    payload = {
        "design": "Paired chronological walk-forward comparison on identical validation snapshots from February 2024 through August 2025; only training history differs.",
        "validation_snapshot_count": len(paired), "validation_voyage_count": len({r["voyage_id"] for r in paired}),
        "old_strong_training_snapshots": strong_snapshots(args.old_features, args.old_arrivals),
        "expanded_strong_training_snapshots": strong_snapshots(args.new_features, args.new_arrivals),
        "by_actual_lead_band": result,
        "interpretation_limit": "Development comparison only. Q4 2025 is not reused here; performance gains require a fresh later holdout before any final claim for a revised model.",
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# Effect of adding 2022–2023 AIS history", "",
             f"This paired chronological walk-forward comparison scores the same {len(paired):,} validation snapshots from February 2024 through August 2025. The validation voyages and labels are identical; the only change is adding 2022–2023 strong-label snapshots to model training. Q4 2025 was not reused.", "",
             f"Strong-label training snapshots increased from {payload['old_strong_training_snapshots']:,} to {payload['expanded_strong_training_snapshots']:,}.", "",
             "| Actual lead band | Voyages | Old training MAE | With 2022–2023 MAE | Change (95% paired CI) | Reduction |", "|---:|---:|---:|---:|---:|---:|"]
    for _, _, band in BANDS:
        x = result[band]
        ci = "—" if x["change_95ci_h_paired_voyage_bootstrap"] is None else f"{x['change_95ci_h_paired_voyage_bootstrap'][0]} to {x['change_95ci_h_paired_voyage_bootstrap'][1]} h"
        lines.append(f"| {band} h | {x['validation_voyages']} | {x['old_voyage_average_mae_h']} h | {x['with_2022_2023_voyage_average_mae_h']} h | {x['change_new_minus_old_h']} h ({ci}) | {x['relative_reduction_percent']}% |")
    lines += ["", "Negative change means lower error with the added history. Confidence intervals resample voyages, preserving within-voyage snapshot clustering. These are development scores, not a final claim; use a fresh later holdout to validate a revised model.", ""]
    Path(args.report).write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
