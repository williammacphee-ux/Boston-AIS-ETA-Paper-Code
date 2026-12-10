#!/usr/bin/env python3
"""Add route and recent-speed features to primary train/validation snapshots."""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import sqlite3
import tempfile
import zipfile
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

EARTH_NM = 3440.065


def norm(s):
    return "".join(c for c in s.strip().lower() if c.isalnum() or c == "_")


def columns(headers):
    aliases = {
        "mmsi": ("mmsi", "mmis"), "time": ("base_date_time", "basedatetime", "timestamp"),
        "lat": ("latitude", "lat"), "lon": ("longitude", "lon", "lng"),
        "sog": ("sog", "speed_over_ground", "speedoverground"),
        "cog": ("cog", "course_over_ground", "courseoverground"),
    }
    by = {norm(h): h for h in headers if h}
    return {k: next((by[a] for a in v if a in by), "") for k, v in aliases.items()}


def num(v):
    try: return float(v) if v and v.strip() else None
    except ValueError: return None


def clean_sog(v):
    return v if v is not None and 0 <= v <= 30 and v != 102.3 else None


def clean_cog(v):
    return v if v is not None and 0 <= v < 360 else None


def haversine(a, b):
    lat1, lon1 = map(math.radians, a); lat2, lon2 = map(math.radians, b)
    dlat, dlon = lat2-lat1, lon2-lon1
    x = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
    return 2*EARTH_NM*math.asin(min(1, math.sqrt(x)))


def bearing(a, b):
    lat1, lat2 = map(math.radians, (a[0], b[0])); dl = math.radians(b[1]-a[1])
    y = math.sin(dl)*math.cos(lat2)
    x = math.cos(lat1)*math.sin(lat2)-math.sin(lat1)*math.cos(lat2)*math.cos(dl)
    return (math.degrees(math.atan2(y, x))+360)%360


def route_zone(lat, lon):
    r = config.ZONE_RULES
    if lat < r["canal_south_of_lat"] and lon < r["canal_west_of_lon"]: return "canal"
    if lat < r["south_of_lat"]: return "south"
    if lat > r["north_of_lat"]: return "north"
    return "direct"


def route_position(lat, lon, zone):
    route = config.ROUTES[zone]
    pts = [config.WAYPOINTS[k] for k in route]
    current = (lat, lon)
    idx = min(range(len(pts)), key=lambda i: haversine(current, pts[i]))
    nextpt = pts[idx]
    dist = haversine(current, nextpt) + sum(haversine(pts[i], pts[i+1]) for i in range(idx, len(pts)-1))
    # Target is first entry into the Buoy B circle, not its center.
    dist = max(0.0, dist - config.BUOY_B_RADIUS_NM)
    return route[idx], bearing(current, nextpt), dist


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ais_zip", nargs="?", default="/Users/williammacphee/Downloads/1502458.csv.zip")
    ap.add_argument("--snapshots", default="data/processed/snapshots_primary_train_val.csv")
    ap.add_argument("--out", default="data/processed/features_primary_train_val.csv")
    ap.add_argument("--summary", default="reports/feature_primary_train_val_summary.json")
    ap.add_argument("--diagnostics", default="reports/route_distance_diagnostics.csv", help="Separate label-based diagnostics; never use as model features")
    args = ap.parse_args()
    snaps = list(csv.DictReader(open(args.snapshots, newline="", encoding="utf-8")))
    ships = {r["mmsi"] for r in snaps}
    start = min(datetime.fromisoformat(r["snap_time"].replace("Z", "+00:00")) for r in snaps)-timedelta(hours=6)
    end = max(datetime.fromisoformat(r["arrival_utc"].replace("Z", "+00:00")) for r in snaps)
    with tempfile.TemporaryDirectory(prefix="boston_eta_features_") as tmp:
        con = sqlite3.connect(Path(tmp)/"p.sqlite")
        con.execute("PRAGMA journal_mode=OFF"); con.execute("PRAGMA synchronous=OFF")
        con.execute("CREATE TABLE p(mmsi TEXT,ts TEXT,lat REAL,lon REAL,sog REAL,cog REAL)")
        batch=[]; scanned=0; kept=0
        with zipfile.ZipFile(args.ais_zip) as z:
            members=[m for m in z.namelist() if m.lower().endswith(".csv")]
            import io
            for member in members:
                with z.open(member) as raw:
                    reader=csv.DictReader(io.TextIOWrapper(raw,encoding="utf-8-sig",errors="replace",newline=""))
                    c=columns(reader.fieldnames or [])
                    for row in reader:
                        scanned+=1
                        m=(row.get(c["mmsi"]) or "").strip()
                        if m not in ships: continue
                        t=(row.get(c["time"]) or "").strip()
                        if len(t)<10 or not (start.date().isoformat() <= t[:10] <= end.date().isoformat()): continue
                        la,lo=num(row.get(c["lat"])),num(row.get(c["lon"]))
                        if la is None or lo is None: continue
                        batch.append((m,t,la,lo,num(row.get(c["sog"])),num(row.get(c["cog"]))))
                        kept+=1
                        if len(batch)>=25000:
                            con.executemany("INSERT INTO p VALUES(?,?,?,?,?,?)",batch); con.commit(); batch.clear()
        if batch: con.executemany("INSERT INTO p VALUES(?,?,?,?,?,?)",batch); con.commit()
        con.execute("CREATE INDEX p_idx ON p(mmsi,ts)"); con.commit()
        byship={}
        for m in ships:
            rows=con.execute("SELECT ts,lat,lon,sog,cog FROM p WHERE mmsi=? ORDER BY ts",(m,)).fetchall()
            pts=[]
            for t,la,lo,so,co in rows:
                dt=datetime.fromisoformat(t.replace("Z","+00:00")).replace(tzinfo=None)
                pts.append((dt,la,lo,clean_sog(so),clean_cog(co)))
            byship[m]=pts
    outcols=list(snaps[0])+["route_zone","next_wp","bearing_next_wp","dist_route_nm","eta_route_h","sog_avg_1h","sog_avg_3h","sog_change_1h","sog_track_1h","closing_speed_kn","min_stopped_6h","stopped_offshore"]
    zones=Counter(); diag=defaultdict(list); feature_missing=Counter()
    diag_cols=["voyage_id","arrival_utc","hours_left","lat","lon","route_zone","next_wp","dist_route_nm","dist_straight_nm","actual_sailed_nm","abs_route_error_nm"]
    with open(args.out,"w",newline="",encoding="utf-8") as f, open(args.diagnostics,"w",newline="",encoding="utf-8") as df:
        w=csv.DictWriter(f,fieldnames=outcols); w.writeheader()
        dw=csv.DictWriter(df,fieldnames=diag_cols); dw.writeheader()
        for r in snaps:
            pts=byship.get(r["mmsi"],[]); t=datetime.fromisoformat(r["snap_time"].replace("Z","+00:00")).replace(tzinfo=None); arrival=datetime.fromisoformat(r["arrival_utc"].replace("Z","+00:00")).replace(tzinfo=None)
            times=[p[0] for p in pts]; idx=bisect.bisect_right(times,t)
            lat,lon=float(r["lat"]),float(r["lon"]); zone=route_zone(lat,lon); wp,brg,dist=route_position(lat,lon,zone)
            def speeds(hours, end=t):
                lo=bisect.bisect_left(times,end-timedelta(hours=hours)); hi=bisect.bisect_right(times,end)
                return [(i,pts[i]) for i in range(lo,hi) if pts[i][3] is not None]
            s1=speeds(1); s3=speeds(3); prev1=speeds(1,t-timedelta(hours=1))
            avg1=sum(p[3] for _,p in s1)/len(s1) if len(s1)>=3 else None
            avg3=sum(p[3] for _,p in s3)/len(s3) if len(s3)>=3 else None
            avgprev=sum(p[3] for _,p in prev1)/len(prev1) if len(prev1)>=3 else None
            track=None
            if len(s1)>=2:
                first,last=s1[0][1],s1[-1][1]; elapsed=(last[0]-first[0]).total_seconds()/3600
                if elapsed>0: track=haversine((first[1],first[2]),(last[1],last[2]))/elapsed
            sog=clean_sog(num(r.get("sog"))); cog=clean_cog(num(r.get("cog")))
            closing=sog*math.cos(math.radians((cog-brg+180)%360-180)) if sog is not None and cog is not None else None
            lo6=bisect.bisect_left(times,t-timedelta(hours=6)); stopped=0.0
            for a,b in zip(pts[lo6:idx-1],pts[lo6+1:idx]):
                dt=(b[0]-a[0]).total_seconds()/3600
                if 0<dt<=1.0 and a[3] is not None and b[3] is not None and a[3]<1 and b[3]<1: stopped+=dt
            stopped_offshore=avg1<1 if avg1 is not None and float(r["dist_straight_nm"])>20 else False
            future=[p for p in pts if t<p[0]<=arrival]
            prev=(lat,lon); actual=0.0
            for p in future: actual+=haversine(prev,(p[1],p[2])); prev=(p[1],p[2])
            speed_for_eta = avg1 if avg1 is not None else (sog if sog is not None else 5.0)
            row=dict(r,route_zone=zone,next_wp=wp,bearing_next_wp=round(brg,3),dist_route_nm=round(dist,3),eta_route_h=round(min(60.0,dist/max(speed_for_eta,0.5)),3),sog_avg_1h=None if avg1 is None else round(avg1,3),sog_avg_3h=None if avg3 is None else round(avg3,3),sog_change_1h=None if avg1 is None or avgprev is None else round(avg1-avgprev,3),sog_track_1h=None if track is None else round(track,3),closing_speed_kn=None if closing is None else round(closing,3),min_stopped_6h=round(stopped,3),stopped_offshore=stopped_offshore)
            w.writerow(row); dw.writerow({"voyage_id":r["voyage_id"],"arrival_utc":r["arrival_utc"],"hours_left":r["hours_left"],"lat":lat,"lon":lon,"route_zone":zone,"next_wp":wp,"dist_route_nm":round(dist,3),"dist_straight_nm":r["dist_straight_nm"],"actual_sailed_nm":round(actual,3),"abs_route_error_nm":round(abs(dist-actual),3)})
            zones[zone]+=1; diag[zone].append((dist,actual,abs(dist-actual)))
            for k in ("sog_avg_1h","sog_avg_3h","sog_change_1h","sog_track_1h","closing_speed_kn"):
                if row[k] in (None,""): feature_missing[k]+=1
    summary={"input_zip":args.ais_zip,"snapshot_input":args.snapshots,"rows":len(snaps),"unique_vessels":len(ships),"raw_rows_scanned":scanned,"target_points_kept":kept,"route_zone_rows":dict(zones),"feature_missing_counts":dict(feature_missing),"route_distance_diagnostics_csv":args.diagnostics,"future_sailed_distance_excluded_from_features":True,"route_vs_sailed_distance_by_zone":{z:{"n":len(v),"route_mean_nm":round(sum(x[0] for x in v)/len(v),2),"actual_mean_nm":round(sum(x[1] for x in v)/len(v),2),"mae_nm":round(sum(x[2] for x in v)/len(v),2)} for z,v in diag.items()},"caveat":"The NOAA polygon event set and east-side inbound screen remain provisional pending review of flagged source candidates. Q4 2025 remains unopened. Route-distance features remain experimental where training-track error is high."}
    Path(args.summary).write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__": main()
