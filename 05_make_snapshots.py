#!/usr/bin/env python3
"""Build train/validation core snapshots from an AccessAIS point ZIP."""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import json
import math
import sqlite3
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path


CENTER_LAT = 42 + 22.71 / 60
CENTER_LON = -(70 + 46.97 / 60)
RADIUS_NM = 6.17
EARTH_RADIUS_NM = 3440.065
CONTEXT_START = "2024-12-01"
TRAIN_END = "2025-09-30"


def norm(value: str) -> str:
    return "".join(ch for ch in value.strip().lower() if ch.isalnum() or ch == "_")


def column_map(headers: list[str]) -> dict[str, str]:
    aliases = {
        "mmsi": ("mmsi", "mmis"),
        "time": ("base_date_time", "basedatetime", "timestamp"),
        "lat": ("latitude", "lat"),
        "lon": ("longitude", "lon", "lng"),
        "sog": ("sog", "speed_over_ground", "speedoverground"),
        "cog": ("cog", "course_over_ground", "courseoverground"),
        "type": ("vessel_type", "vesseltype", "vesseltypecode"),
        "length": ("vessel_length", "length", "vessellength"),
        "width": ("width", "vessel_width", "vesselwidth"),
        "draft": ("draft",),
    }
    by_name = {norm(h): h for h in headers if h}
    result = {}
    for key, options in aliases.items():
        result[key] = next((by_name[name] for name in options if name in by_name), "")
    missing = [key for key in ("mmsi", "time", "lat", "lon") if not result[key]]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    return result


def number(value: str | None) -> float | None:
    if value is None or not value.strip():
        return None
    try:
        return float(value)
    except ValueError:
        return None


def clean_sog(value: float | None) -> float | None:
    if value is None or value < 0 or value > 30 or value == 102.3:
        return None
    return value


def clean_cog(value: float | None) -> float | None:
    if value is None or value < 0 or value >= 360:
        return None
    return value


def distance_nm(lat: float, lon: float) -> float:
    lat1, lat2 = math.radians(CENTER_LAT), math.radians(lat)
    dlat = lat2 - lat1
    dlon = math.radians(lon - CENTER_LON)
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_NM * math.asin(min(1.0, math.sqrt(a)))


def distance_to_polygon_nm(lat: float, lon: float, ring: list[list[float]]) -> float:
    """Approximate shortest local-plane distance to the official NOAA polygon."""
    inside = False
    j = len(ring) - 1
    for i, (xi, yi) in enumerate(ring):
        xj, yj = ring[j]
        if ((yi > lat) != (yj > lat)) and lon < (xj - xi) * (lat - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    if inside:
        return 0.0
    scale_x = 60 * math.cos(math.radians(lat))
    best = float("inf")
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        ax, ay = (x1 - lon) * scale_x, (y1 - lat) * 60
        bx, by = (x2 - lon) * scale_x, (y2 - lat) * 60
        dx, dy = bx - ax, by - ay
        denom = dx * dx + dy * dy
        t = 0.0 if denom == 0 else max(0.0, min(1.0, -(ax * dx + ay * dy) / denom))
        best = min(best, math.hypot(ax + t * dx, ay + t * dy))
    return best


def ceil_half_hour(value: datetime) -> datetime:
    base = value.replace(minute=0, second=0, microsecond=0)
    if value.minute == 0 and value.second == 0 and value.microsecond == 0:
        return base
    if value.minute < 30:
        return base.replace(minute=30)
    if value.minute == 30 and value.second == 0 and value.microsecond == 0:
        return base.replace(minute=30)
    return base + timedelta(hours=1)


def csv_members(path: Path):
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if not members:
                raise ValueError(f"No CSV member found in {path}")
            for member in members:
                with archive.open(member) as raw:
                    import io

                    yield member, io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline="")
    else:
        stream = path.open("r", encoding="utf-8-sig", errors="replace", newline="")
        yield str(path), stream


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ais_zip", help="Expanded-area NOAA AIS CSV/ZIP archive")
    parser.add_argument("--arrivals", default="reports/arrivals.csv")
    parser.add_argument("--polygon", default="data/reference/boston_precautionary_area_noaa_enc.geojson")
    parser.add_argument("--train-start", default="2025-01-01")
    parser.add_argument("--train-end", default=TRAIN_END)
    parser.add_argument("--context-start", default=CONTEXT_START)
    parser.add_argument("--out", default="data/processed/snapshots_train_val.csv")
    parser.add_argument("--summary", default="reports/snapshot_core_summary.json")
    args = parser.parse_args()
    ais_path = Path(args.ais_zip)
    arrivals_path = Path(args.arrivals)
    if not ais_path.is_file() or not arrivals_path.is_file():
        parser.error("Both the AIS archive and arrival CSV must exist")

    with arrivals_path.open("r", encoding="utf-8", newline="") as f:
        arrivals = [r for r in csv.DictReader(f) if args.train_start <= r["arrival_utc"][:10] <= args.train_end]
    target_mmsis = {r["mmsi"] for r in arrivals}
    boundary_doc = json.loads(Path(args.polygon).read_text(encoding="utf-8"))
    if len(boundary_doc.get("features", [])) != 1:
        parser.error("Expected a single NOAA Boston precautionary-area polygon feature")
    boundary_ring = boundary_doc["features"][0]["geometry"]["coordinates"][0]

    with tempfile.TemporaryDirectory(prefix="boston_eta_snapshots_") as tmp:
        con = sqlite3.connect(Path(tmp) / "points.sqlite")
        con.execute("PRAGMA journal_mode=OFF")
        con.execute("PRAGMA synchronous=OFF")
        con.execute("PRAGMA temp_store=FILE")
        con.execute("CREATE TABLE p (mmsi TEXT, ts TEXT, lat REAL, lon REAL, sog REAL, cog REAL, vessel_type INTEGER, length REAL, width REAL, draft REAL)")
        batch = []
        scanned_rows = 0
        kept_points = 0
        for source_name, stream in csv_members(ais_path):
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                raise ValueError(f"No CSV header in {source_name}")
            cols = column_map(reader.fieldnames)
            for row in reader:
                scanned_rows += 1
                mmsi = (row.get(cols["mmsi"]) or "").strip()
                if mmsi not in target_mmsis:
                    continue
                stamp = (row.get(cols["time"]) or "").strip()
                if len(stamp) < 10 or not (args.context_start <= stamp[:10] <= args.train_end):
                    continue
                lat, lon = number(row.get(cols["lat"])), number(row.get(cols["lon"]))
                if lat is None or lon is None:
                    continue
                try:
                    vessel_type = int(float(row.get(cols["type"]) or "")) if cols["type"] else None
                except ValueError:
                    vessel_type = None
                batch.append((
                    mmsi, stamp, lat, lon,
                    number(row.get(cols["sog"])) if cols["sog"] else None,
                    number(row.get(cols["cog"])) if cols["cog"] else None,
                    vessel_type,
                    number(row.get(cols["length"])) if cols["length"] else None,
                    number(row.get(cols["width"])) if cols["width"] else None,
                    number(row.get(cols["draft"])) if cols["draft"] else None,
                ))
                kept_points += 1
                if len(batch) >= 20000:
                    con.executemany("INSERT INTO p VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", batch)
                    con.commit()
                    batch.clear()
            stream.close()
        if batch:
            con.executemany("INSERT INTO p VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", batch)
            con.commit()
        con.execute("CREATE INDEX p_by_ship_time ON p(mmsi, ts)")
        con.commit()

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        columns = [
            "voyage_id", "mmsi", "snap_time", "arrival_utc", "hours_left", "lat", "lon", "sog", "cog",
            "ping_age_min", "dist_straight_nm", "eta_base_h", "vessel_type", "length", "width", "draft",
        ]
        snapshots = 0
        dropped_no_ping = 0
        dropped_other_port = 0
        rows_by_month = Counter()
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for mmsi in sorted(target_mmsis):
                raw_points = con.execute(
                    "SELECT ts, lat, lon, sog, cog, vessel_type, length, width, draft FROM p WHERE mmsi=? ORDER BY ts",
                    (mmsi,),
                ).fetchall()
                points = []
                for row in raw_points:
                    stamp = datetime.fromisoformat(row[0])
                    if stamp.tzinfo is not None:
                        stamp = stamp.replace(tzinfo=None)
                    points.append((stamp, *row[1:]))
                times = [p[0] for p in points]
                if not times:
                    continue
                for arrival in (r for r in arrivals if r["mmsi"] == mmsi):
                    arrival_time = datetime.fromisoformat(arrival["arrival_utc"]).replace(tzinfo=None)
                    first = ceil_half_hour(arrival_time - timedelta(hours=30))
                    last = (arrival_time - timedelta(hours=1)).replace(minute=30 if (arrival_time - timedelta(hours=1)).minute >= 30 else 0, second=0, microsecond=0)
                    if last > arrival_time - timedelta(hours=1):
                        last -= timedelta(minutes=30)
                    snap = first
                    while snap <= last:
                        idx = bisect.bisect_right(times, snap) - 1
                        if idx < 0 or snap - times[idx] > timedelta(minutes=30):
                            dropped_no_ping += 1
                            snap += timedelta(minutes=30)
                            continue
                        point = points[idx]
                        lat, lon = float(point[1]), float(point[2])
                        sog = clean_sog(point[3])
                        cog = clean_cog(point[4])
                        ping_age = (snap - point[0]).total_seconds() / 60
                        distance_to_center = distance_nm(lat, lon)
                        distance = distance_to_polygon_nm(lat, lon, boundary_ring)

                        # Drop snapshots where a ship appears to still be stopped in another port.
                        left = bisect.bisect_left(times, snap - timedelta(hours=3))
                        speeds = [clean_sog(p[3]) for p in points[left:idx + 1]]
                        valid_speeds = [v for v in speeds if v is not None]
                        if distance_to_center > 40 and len(valid_speeds) >= 3 and sum(valid_speeds) / len(valid_speeds) < 1:
                            dropped_other_port += 1
                            snap += timedelta(minutes=30)
                            continue

                        hours_left = (arrival_time - snap).total_seconds() / 3600
                        baseline_eta = None if sog is None else min(60.0, distance / max(sog, 0.5))
                        writer.writerow({
                            "voyage_id": arrival["voyage_id"],
                            "mmsi": mmsi,
                            "snap_time": snap.isoformat(timespec="seconds") + "Z",
                            "arrival_utc": arrival["arrival_utc"],
                            "hours_left": round(hours_left, 6),
                            "lat": lat,
                            "lon": lon,
                            "sog": sog,
                            "cog": cog,
                            "ping_age_min": round(ping_age, 3),
                            "dist_straight_nm": round(distance, 6),
                            "eta_base_h": None if baseline_eta is None else round(baseline_eta, 6),
                            "vessel_type": point[5],
                            "length": point[6],
                            "width": point[7],
                            "draft": point[8],
                        })
                        snapshots += 1
                        rows_by_month[arrival_time.strftime("%Y-%m")] += 1
                        snap += timedelta(minutes=30)

        summary = {
            "input": str(ais_path),
            "arrival_input": str(arrivals_path),
            "arrivals_used": len(arrivals),
            "arrivals_months": sorted({r["arrival_utc"][:7] for r in arrivals}),
            "ais_rows_scanned": scanned_rows,
            "target_vessel_points_loaded": kept_points,
            "snapshots_written": snapshots,
            "snapshots_dropped_no_recent_ping": dropped_no_ping,
            "snapshots_dropped_other_port_rule": dropped_other_port,
            "snapshot_rows_by_arrival_month": dict(sorted(rows_by_month.items())),
            "output_csv": str(out),
            "notes": [
                f"Train/validation arrivals only: {args.train_start} through {args.train_end}. October-December 2025 snapshots were not generated.",
                "Each feature uses the latest same-vessel ping at or before snapshot time, at most 30 minutes old.",
                "Core baseline distance is the approximate shortest distance to the current NOAA ENC Boston precautionary-area polygon; baseline ETA uses current SOG floored at 0.5 kn and capped at 60 h.",
                "The target is actual hours left to the first detected inbound crossing of the supplied arrival boundary. The output is CSV because no Parquet writer is installed in the available Python runtimes.",
            ],
        }
        summary_path = Path(args.summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
