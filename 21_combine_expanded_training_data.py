#!/usr/bin/env python3
"""Combine disjoint 2022-23 and 2024-Sep 2025 development data."""
import argparse
import csv
from pathlib import Path


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--older-features", default="data/processed/features_2022_2023_expanded.csv")
    ap.add_argument("--newer-features", default="data/processed/features_historical_all_vessels.csv")
    ap.add_argument("--older-arrivals", default="reports/arrivals_2022_2023_expanded_audited.csv")
    ap.add_argument("--newer-arrivals", default="reports/arrivals_official_historical_all_vessels_audited.csv")
    ap.add_argument("--features-out", default="data/processed/features_historical_2022_2025_all_vessels.csv")
    ap.add_argument("--arrivals-out", default="reports/arrivals_historical_2022_2025_all_vessels_audited.csv")
    args = ap.parse_args()
    older_f, newer_f = read(args.older_features), read(args.newer_features)
    older_a, newer_a = read(args.older_arrivals), read(args.newer_arrivals)
    if list(older_f[0]) != list(newer_f[0]):
        raise ValueError("Feature schemas differ; refusing to concatenate")
    features = older_f + newer_f
    arrivals = older_a + newer_a
    feature_ids = [r["voyage_id"] for r in features]
    arrival_ids = [r["voyage_id"] for r in arrivals]
    feature_keys = [(r["voyage_id"], r["snap_time"]) for r in features]
    if len(feature_keys) != len(set(feature_keys)) or len(arrival_ids) != len(set(arrival_ids)):
        raise ValueError("Duplicate voyage/snapshot keys or arrival IDs detected")
    if set(feature_ids) - set(arrival_ids):
        raise ValueError("Feature rows contain voyages missing from combined arrival table")
    features.sort(key=lambda r: (r["arrival_utc"], r["voyage_id"], r["snap_time"]))
    arrivals.sort(key=lambda r: (r["arrival_utc"], r["voyage_id"]))
    write(args.features_out, features)
    write(args.arrivals_out, arrivals)
    print({
        "feature_rows": len(features), "feature_voyages": len(set(feature_ids)),
        "candidate_arrivals": len(arrivals), "candidate_years": sorted({r["arrival_utc"][:4] for r in arrivals}),
        "strong_arrivals": sum(r["prearrival_heading_status"] == "direction_confirmed_by_course_and_track" for r in arrivals),
        "features_out": args.features_out, "arrivals_out": args.arrivals_out,
    })


if __name__ == "__main__":
    main()
