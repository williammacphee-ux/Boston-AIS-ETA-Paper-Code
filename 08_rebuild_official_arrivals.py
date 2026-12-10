#!/usr/bin/env python3
"""Rebuild provisional Boston arrivals against the NOAA chart polygon."""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import sqlite3
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path


STUDY_START = "2025-01-01"
STUDY_END = "2025-12-31"
MIN_LENGTH_M = 100.0
MAX_GAP_HOURS = 6
REPEAT_HOURS = 12
BUOY_LON = -70.78283333333333


def norm(s):
    return "".join(ch for ch in (s or "").strip().lower() if ch.isalnum() or ch == "_")


def columns(headers):
    aliases = {
        "mmsi": ("mmsi", "mmis"), "time": ("base_date_time", "basedatetime", "timestamp"),
        "lat": ("latitude", "lat"), "lon": ("longitude", "lon", "lng"),
        "length": ("vessel_length", "length", "vessellength"),
        "type": ("vessel_type", "vesseltype", "vesseltypecode"),
    }
    by = {norm(h): h for h in headers if h}
    result = {k: next((by[a] for a in vals if a in by), "") for k, vals in aliases.items()}
    if not all(result[k] for k in ("mmsi", "time", "lat", "lon", "type")):
        raise ValueError("AIS CSV is missing required MMSI/time/position/type fields")
    return result


def number(x):
    try: return float(x) if x and x.strip() else None
    except ValueError: return None


def inside(lon, lat, ring):
    hit = False
    j = len(ring) - 1
    for i, (xi, yi) in enumerate(ring):
        xj, yj = ring[j]
        if ((yi > lat) != (yj > lat)) and lon < (xj - xi) * (lat - yi) / (yj - yi) + xi:
            hit = not hit
        j = i
    return hit


def ceil_half_hour(dt):
    base = dt.replace(minute=0, second=0, microsecond=0)
    if dt.minute == 0 and dt.second == 0 and dt.microsecond == 0: return base
    if dt.minute < 30: return base.replace(minute=30)
    if dt.minute == 30 and dt.second == 0 and dt.microsecond == 0: return base.replace(minute=30)
    return base + timedelta(hours=1)


def band_coverage(arrival, times, low, high):
    snap = ceil_half_hour(arrival - timedelta(hours=high))
    last = arrival - timedelta(hours=low)
    while snap <= last:
        i = bisect.bisect_right(times, snap) - 1
        if i >= 0 and timedelta(0) <= snap - times[i] <= timedelta(minutes=30): return True
        snap += timedelta(minutes=30)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ais_zip", nargs="?", default="/Users/williammacphee/Downloads/1502458.csv.zip")
    ap.add_argument("--circle-events", default="reports/arrivals_preliminary.csv")
    ap.add_argument("--polygon", default="data/reference/boston_precautionary_area_noaa_enc.geojson")
    ap.add_argument("--study-start", default=STUDY_START)
    ap.add_argument("--study-end", default=STUDY_END)
    ap.add_argument("--all-mmsis", action="store_true", help="Screen all MMSIs in the archive with AIS vessel types 70-89")
    ap.add_argument("--out", default="reports/arrivals_official_polygon_candidates.csv")
    ap.add_argument("--summary", default="reports/arrival_official_polygon_summary.json")
    args = ap.parse_args()
    context_start = (datetime.fromisoformat(args.study_start) - timedelta(days=31)).date().isoformat()

    circle_rows = list(csv.DictReader(open(args.circle_events, newline="", encoding="utf-8")))
    target_mmsis = set() if args.all_mmsis else {r["mmsi"] for r in circle_rows}
    doc = json.loads(Path(args.polygon).read_text(encoding="utf-8"))
    if len(doc.get("features", [])) != 1: raise ValueError("Expected one Boston precautionary-area polygon feature")
    ring = doc["features"][0]["geometry"]["coordinates"][0]

    with tempfile.TemporaryDirectory(prefix="boston_official_arrivals_") as tmp:
        con = sqlite3.connect(Path(tmp) / "p.sqlite")
        con.execute("PRAGMA journal_mode=OFF"); con.execute("PRAGMA synchronous=OFF")
        con.execute("PRAGMA temp_store=FILE")
        con.execute("CREATE TABLE p(mmsi TEXT, ts TEXT, lat REAL, lon REAL, length REAL, typ INTEGER)")
        batch = []; scanned = kept = 0
        with zipfile.ZipFile(args.ais_zip) as z:
            members = [m for m in z.namelist() if m.lower().endswith(".csv")]
            import io
            for member in members:
                with z.open(member) as raw:
                    reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline=""))
                    col = columns(reader.fieldnames or [])
                    for row in reader:
                        scanned += 1
                        m = (row.get(col["mmsi"]) or "").strip()
                        if not args.all_mmsis and m not in target_mmsis: continue
                        stamp = (row.get(col["time"]) or "").strip()
                        if len(stamp) < 10 or not (context_start <= stamp[:10] <= args.study_end): continue
                        try: typ = int(float(row.get(col["type"]) or ""))
                        except ValueError: continue
                        if not 70 <= typ <= 89: continue
                        if args.all_mmsis: target_mmsis.add(m)
                        lat, lon = number(row.get(col["lat"])), number(row.get(col["lon"]))
                        if lat is None or lon is None: continue
                        length = number(row.get(col["length"])) if col["length"] else None
                        batch.append((m, stamp, lat, lon, length, typ)); kept += 1
                        if len(batch) >= 25000:
                            con.executemany("INSERT INTO p VALUES(?,?,?,?,?,?)", batch); con.commit(); batch.clear()
        if batch: con.executemany("INSERT INTO p VALUES(?,?,?,?,?,?)", batch); con.commit()
        con.execute("CREATE INDEX p_ship_time ON p(mmsi,ts)"); con.commit()

        raw_events = []; q4_coverage = Counter(); non_east = 0; skipped_gap = 0
        for (mmsi,) in con.execute("SELECT DISTINCT mmsi FROM p ORDER BY mmsi"):
            rows = con.execute("SELECT ts,lat,lon,length,typ FROM p WHERE mmsi=? ORDER BY ts", (mmsi,)).fetchall()
            pts = []
            latest_length = None
            for ts, lat, lon, length, typ in rows:
                if length is not None and length > 0: latest_length = float(length)
                dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                pts.append((dt, float(lat), float(lon), latest_length, int(typ)))
            times = [p[0] for p in pts]
            for prev, cur in zip(pts, pts[1:]):
                gap_h = (cur[0] - prev[0]).total_seconds() / 3600
                if not (prev[0].date() < cur[0].date() or cur[0].isoformat()[:10] >= args.study_start): continue
                if cur[0].isoformat()[:10] < args.study_start or cur[0].isoformat()[:10] > args.study_end: continue
                if gap_h <= 0 or gap_h > MAX_GAP_HOURS: continue
                prev_in = inside(prev[2], prev[1], ring)
                curr_in = inside(cur[2], cur[1], ring)
                if prev_in or not curr_in: continue
                if cur[3] is None or cur[3] < MIN_LENGTH_M: continue
                if cur[2] <= BUOY_LON:
                    non_east += 1; continue
                raw_events.append({
                    "voyage_id": f"{mmsi}_{cur[0].strftime('%Y%m%dT%H%M%S')}", "mmsi": mmsi,
                    "arrival_utc": cur[0].isoformat(), "lat": cur[1], "lon": cur[2],
                    "vessel_type": cur[4], "length_m": cur[3], "crossing_ping_gap_min": round(gap_h * 60, 2),
                    "crossing_gap_over_30m": gap_h > 0.5,
                    "has_6h_band": band_coverage(cur[0], times, 5, 7),
                    "has_12h_band": band_coverage(cur[0], times, 11, 13),
                    "has_24h_band": band_coverage(cur[0], times, 23, 25),
                })

        raw_events.sort(key=lambda r: (r["mmsi"], r["arrival_utc"]))
        kept_events = []; previous = {}
        for event in raw_events:
            stamp = datetime.fromisoformat(event["arrival_utc"])
            old = previous.get(event["mmsi"])
            if old is not None and stamp - old < timedelta(hours=REPEAT_HOURS):
                continue
            kept_events.append(event); previous[event["mmsi"]] = stamp

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        fields = list(kept_events[0]) + ["approach_side"] if kept_events else []
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
            for event in kept_events:
                event["approach_side"] = "east"; writer.writerow(event)
        q4 = [r for r in kept_events if r["arrival_utc"].startswith(("2025-10", "2025-11", "2025-12"))]
        summary = {
            "ais_zip": args.ais_zip, "boundary_source": "NOAA ENC Shipping Lanes and Regulations FeatureServer, Boston Precautionary Areas polygon OBJECTID 145024",
            "polygon": args.polygon, "candidate_source_mmsi_count": len(target_mmsis),
            "study_period": {"start": args.study_start, "end": args.study_end},
            "raw_rows_scanned": scanned, "target_ais_points_kept": kept, "raw_polygon_entries_east_side": len(raw_events),
            "non_east_polygon_entries_skipped": non_east, "repeat_events_grouped_with_12h_from_previous_kept_event": len(raw_events)-len(kept_events),
            "official_polygon_candidates": len(kept_events), "q4_candidates": len(q4),
            "q4_with_6h_band_snapshot": sum(r["has_6h_band"] for r in q4),
            "q4_with_12h_band_snapshot": sum(r["has_12h_band"] for r in q4),
            "q4_with_24h_band_snapshot": sum(r["has_24h_band"] for r in q4),
            "q4_by_month": dict(sorted(Counter(r["arrival_utc"][:7] for r in q4).items())),
            "q4_crossings_over_30m": sum(r["crossing_gap_over_30m"] for r in q4),
            "notes": [
                "The point-in-polygon boundary follows the current NOAA ENC polygon rather than the full-radius circle approximation.",
                "The east-of-Buoy-B screen remains a provisional inbound rule; the 2025 Q4 period is used here only for label-count coverage, not model fitting or scoring.",
                "All MMSIs with AIS vessel types 70-89 were screened for the requested study period." if args.all_mmsis else "Candidate MMSIs are seeded from all-circle crossings in the prior full-archive screen; arrivals of vessels absent from that list are outside this targeted recomputation.",
            ],
            "output": args.out,
        }
        Path(args.summary).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()
