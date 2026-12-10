#!/usr/bin/env python3
"""Build a clipped, rowwise land mask from Natural Earth 1:10m land polygons."""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/reference/ne_10m_land.geojson"
OUTPUT = ROOT / "figures/land_mask_runs_from_natural_earth.csv"
WEST, EAST, SOUTH, NORTH = -72.0, -64.4, 38.3, 44.2
STEP = 0.001


def ring_intervals(ring, y):
    crossings = []
    for a, b in zip(ring, ring[1:]):
        x1, y1 = a[:2]
        x2, y2 = b[:2]
        if (y1 <= y < y2) or (y2 <= y < y1):
            crossings.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
    crossings.sort()
    return [(crossings[i], crossings[i + 1]) for i in range(0, len(crossings) - 1, 2)
            if crossings[i] < crossings[i + 1]]


def subtract(base, holes):
    result = base
    for h0, h1 in holes:
        next_result = []
        for a, b in result:
            if h1 <= a or h0 >= b:
                next_result.append((a, b))
            else:
                if a < h0:
                    next_result.append((a, h0))
                if h1 < b:
                    next_result.append((h1, b))
        result = next_result
    return result


def merge(intervals):
    intervals.sort()
    out = []
    for a, b in intervals:
        a, b = max(WEST, a), min(EAST, b)
        if a >= b:
            continue
        if out and a <= out[-1][1] + 1e-9:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


data = json.loads(SOURCE.read_text())
polygons = []
for feature in data["features"]:
    geom = feature["geometry"]
    parts = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    for rings in parts:
        coords = [p for ring in rings for p in ring]
        if not coords:
            continue
        bounds = (min(p[0] for p in coords), min(p[1] for p in coords),
                  max(p[0] for p in coords), max(p[1] for p in coords))
        if bounds[2] >= WEST and bounds[0] <= EAST and bounds[3] >= SOUTH and bounds[1] <= NORTH:
            polygons.append((rings, bounds))

# Keep exact grid intervals together vertically, resulting in compact rectangles.
active = {}
rects = []
row = 0
while SOUTH + row * STEP < NORTH:
    y0 = SOUTH + row * STEP
    y = y0 + STEP / 2
    intervals = []
    for rings, (xmin, ymin, xmax, ymax) in polygons:
        if not (ymin <= y < ymax):
            continue
        outer = ring_intervals(rings[0], y)
        holes = [i for ring in rings[1:] for i in ring_intervals(ring, y)]
        intervals.extend(subtract(outer, holes))
    current = {(round(max(WEST, a) / STEP), round(min(EAST, b) / STEP))
               for a, b in merge(intervals)}
    current.discard((round(WEST / STEP), round(WEST / STEP)))
    for key in list(active):
        if key not in current:
            start_y = active.pop(key)
            rects.append((key[0] * STEP, key[1] * STEP, SOUTH + start_y * STEP, y0))
    for key in current:
        active.setdefault(key, row)
    row += 1

end_y = SOUTH + row * STEP
for (x0, x1), start_y in active.items():
    rects.append((x0 * STEP, x1 * STEP, SOUTH + start_y * STEP, end_y))

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["lon_min", "lon_max", "lat_min", "lat_max"])
    for rect in rects:
        w.writerow([f"{v:.6f}" for v in rect])
print(f"Wrote {len(rects):,} land rectangles to {OUTPUT}")
