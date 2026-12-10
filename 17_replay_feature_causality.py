#!/usr/bin/env python3
"""Replay snapshot features with all post-snapshot AIS points excluded."""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import sys
import zipfile
import io
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
import importlib.util

feature_spec = importlib.util.spec_from_file_location("feature_builder", Path(__file__).with_name("06_add_features.py"))
feature_builder = importlib.util.module_from_spec(feature_spec)
feature_spec.loader.exec_module(feature_builder)
snapshot_spec = importlib.util.spec_from_file_location("snapshot_builder", Path(__file__).with_name("05_make_snapshots.py"))
snapshot_builder = importlib.util.module_from_spec(snapshot_spec)
snapshot_spec.loader.exec_module(snapshot_builder)

CAUSAL_FIELDS = ["sog_avg_1h", "sog_avg_3h", "sog_change_1h", "sog_track_1h",
                 "closing_speed_kn", "min_stopped_6h", "stopped_offshore"]
CORE_FIELDS = ["lat", "lon", "sog", "cog", "ping_age_min", "dist_straight_nm", "eta_base_h",
               "vessel_type", "length", "width", "draft"]


def parse_dt(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None)


def num(v):
    try:
        return float(v) if v not in (None, "") else None
    except (ValueError, TypeError):
        return None


def point_columns(headers):
    names = snapshot_builder.column_map(headers)
    for key in ("mmsi", "time", "lat", "lon"):
        if not names[key]:
            raise ValueError(f"AIS file is missing required column: {key}")
    return names


def route_bearing(lat, lon):
    zone = feature_builder.route_zone(lat, lon)
    _, bearing, _ = feature_builder.route_position(lat, lon, zone)
    return zone, bearing


def as_number(row, field):
    v = row.get(field)
    return None if v in (None, "") else float(v)


def equal_value(expected, actual, tol=0.0011):
    if expected in (None, "") or actual is None:
        return expected in (None, "") and actual is None
    if isinstance(expected, bool):
        return bool(actual) is expected
    try:
        return math.isclose(float(expected), float(actual), rel_tol=0.0, abs_tol=tol)
    except (TypeError, ValueError):
        return str(expected) == str(actual)


def replay(row, byship, boundary_ring):
    t = parse_dt(row["snap_time"])
    pts = byship.get(row["mmsi"], [])
    times = [p[0] for p in pts]
    idx = bisect.bisect_right(times, t)
    result = {k: None for k in CAUSAL_FIELDS}
    if idx == 0:
        return result, None

    latest = pts[idx - 1]
    ping_age = (t - latest[0]).total_seconds() / 60
    core = {"lat": latest[1], "lon": latest[2], "sog": latest[3], "cog": latest[4], "ping_age_min": ping_age,
            "vessel_type": latest[6], "length": latest[7], "width": latest[8], "draft": latest[9]}
    boundary_distance = snapshot_builder.distance_to_polygon_nm(latest[1], latest[2], boundary_ring)
    core["dist_straight_nm"] = round(boundary_distance, 6)
    core["eta_base_h"] = None if latest[3] is None else round(min(60.0, boundary_distance / max(latest[3], 0.5)), 6)
    if ping_age > 30:
        core = {k: None for k in CORE_FIELDS}

    def speeds(hours, end=t):
        lo = bisect.bisect_left(times, end - timedelta(hours=hours))
        hi = bisect.bisect_right(times, end)
        return [(i, pts[i]) for i in range(lo, hi) if pts[i][3] is not None]

    s1, s3 = speeds(1), speeds(3)
    previous = speeds(1, t - timedelta(hours=1))
    avg1 = sum(p[3] for _, p in s1) / len(s1) if len(s1) >= 3 else None
    avg3 = sum(p[3] for _, p in s3) / len(s3) if len(s3) >= 3 else None
    avgprev = sum(p[3] for _, p in previous) / len(previous) if len(previous) >= 3 else None
    track = None
    if len(s1) >= 2:
        first, last = s1[0][1], s1[-1][1]
        elapsed = (last[0] - first[0]).total_seconds() / 3600
        if elapsed > 0:
            track = feature_builder.haversine((first[1], first[2]), (last[1], last[2])) / elapsed

    lat, lon = float(row["lat"]), float(row["lon"])
    zone, bearing = route_bearing(lat, lon)
    sog = feature_builder.clean_sog(num(row.get("sog")))
    cog = feature_builder.clean_cog(num(row.get("cog")))
    closing = sog * math.cos(math.radians((cog - bearing + 180) % 360 - 180)) if sog is not None and cog is not None else None

    lo6 = bisect.bisect_left(times, t - timedelta(hours=6))
    stopped = 0.0
    for a, b in zip(pts[lo6:idx - 1], pts[lo6 + 1:idx]):
        dt = (b[0] - a[0]).total_seconds() / 3600
        if 0 < dt <= 1.0 and a[5] is not None and b[5] is not None and a[5] < 1 and b[5] < 1:
            stopped += dt
    result.update({
        "sog_avg_1h": None if avg1 is None else round(avg1, 3),
        "sog_avg_3h": None if avg3 is None else round(avg3, 3),
        "sog_change_1h": None if avg1 is None or avgprev is None else round(avg1 - avgprev, 3),
        "sog_track_1h": None if track is None else round(track, 3),
        "closing_speed_kn": None if closing is None else round(closing, 3),
        "min_stopped_6h": round(stopped, 3),
        "stopped_offshore": avg1 < 1 if avg1 is not None and float(row["dist_straight_nm"]) > 20 else False,
    })
    return result, core


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ais_zip", nargs="?", default="/Users/williammacphee/Downloads/1502458.csv.zip")
    ap.add_argument("--features", default="data/processed/features_historical_all_vessels.csv")
    ap.add_argument("--out", default="reports/feature_causality_replay_all_vessels.json")
    ap.add_argument("--cases", default="reports/feature_causality_replay_mismatches_all_vessels.csv")
    args = ap.parse_args()

    with open(args.features, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    polygon_doc = json.loads(Path("data/reference/boston_precautionary_area_noaa_enc.geojson").read_text(encoding="utf-8"))
    boundary_ring = polygon_doc["features"][0]["geometry"]["coordinates"][0]
    windows = {}
    for r in rows:
        t = parse_dt(r["snap_time"])
        if r["mmsi"] not in windows:
            windows[r["mmsi"]] = [t - timedelta(hours=6), t]
        else:
            windows[r["mmsi"]][0] = min(windows[r["mmsi"]][0], t - timedelta(hours=6))
            windows[r["mmsi"]][1] = max(windows[r["mmsi"]][1], t)

    byship = defaultdict(list)
    scanned = kept = 0
    with zipfile.ZipFile(args.ais_zip) as archive:
        members = [m for m in archive.namelist() if m.lower().endswith(".csv")]
        if not members:
            raise ValueError("AIS ZIP does not contain a CSV member")
        for member in members:
            with archive.open(member) as raw:
                reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline=""))
                cols = point_columns(reader.fieldnames or [])
                for source in reader:
                    scanned += 1
                    mmsi = (source.get(cols["mmsi"]) or "").strip()
                    if mmsi not in windows:
                        continue
                    stamp = (source.get(cols["time"]) or "").strip()
                    if len(stamp) < 10:
                        continue
                    start, end = windows[mmsi]
                    if not start.date().isoformat() <= stamp[:10] <= end.date().isoformat():
                        continue
                    dt = parse_dt(stamp)
                    if dt < start or dt > end:
                        continue
                    lat, lon = num(source.get(cols["lat"])), num(source.get(cols["lon"]))
                    if lat is None or lon is None:
                        continue
                    sog = feature_builder.clean_sog(num(source.get(cols["sog"])))
                    cog = feature_builder.clean_cog(num(source.get(cols["cog"])))
                    try:
                        vessel_type = int(float(source.get(cols["type"]) or "")) if cols.get("type") else None
                    except ValueError:
                        vessel_type = None
                    byship[mmsi].append((dt, lat, lon, sog, cog, sog, vessel_type,
                                        num(source.get(cols["length"])), num(source.get(cols["width"])),
                                        num(source.get(cols["draft"]))))
                    kept += 1
    for pts in byship.values():
        pts.sort(key=lambda p: p[0])

    mismatches = []
    field_mismatches = Counter()
    for r in rows:
        generated, core = replay(r, byship, boundary_ring)
        for field in CAUSAL_FIELDS:
            if not equal_value(r.get(field), generated[field]):
                field_mismatches[field] += 1
                mismatches.append({"voyage_id": r["voyage_id"], "snap_time": r["snap_time"], "field": field,
                                   "saved_value": r.get(field, ""), "replay_value": generated[field]})
        for field in CORE_FIELDS:
            if not equal_value(r.get(field), core.get(field) if core else None):
                field_mismatches["snapshot_" + field] += 1
                mismatches.append({"voyage_id": r["voyage_id"], "snap_time": r["snap_time"], "field": "snapshot_" + field,
                                   "saved_value": r.get(field, ""), "replay_value": core.get(field) if core else None})

    summary = {
        "source_archive": args.ais_zip, "feature_file": args.features,
        "method": "For each snapshot, replay features from that vessel's AIS points no later than the snapshot timestamp; later observations are excluded before computation.",
        "snapshots_checked": len(rows), "vessels_checked": len(windows),
        "archive_rows_scanned": scanned, "causal_source_points_loaded": kept,
        "fields_checked": CORE_FIELDS + CAUSAL_FIELDS,
        "field_mismatch_counts": dict(field_mismatches), "total_field_mismatches": len(mismatches),
        "result": "pass" if not mismatches else "review_required",
        "mismatch_details_csv": args.cases if mismatches else None,
        "scope_limit": "Checks core snapshot point/time fields and current/recent-speed feature fields; target and future-distance fields are excluded from this replay.",
    }
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if mismatches:
        with open(args.cases, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(mismatches[0]))
            writer.writeheader(); writer.writerows(mismatches)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
