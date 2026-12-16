"""Step 5f: download NASA FIRMS active-fire hotspots around the triangulated fires (science-quality archives).

For every fire in tri_<tag>_rect_fires.csv (t_first in UTC) the days D-1 .. D+2 (D = UTC date of t_first) are needed;
the union of those days is cut into runs of <= --max_days consecutive days and one FIRMS area query is made per run and
source, over one box that holds every fire and its matched WFIGS origin (+ --margin degrees).

Sources (archive "SP" = standard processing; the dates each one covers come from FIRMS' data_availability):
  MODIS_SP (Terra + Aqua, 1 km), VIIRS_SNPP_SP (375 m), VIIRS_NOAA20_SP (375 m, from 2018-04-01).
GOES is in FIRMS only from 2022-08, after our fires.

The MAP_KEY is read from the environment variable FIRMS_MAP_KEY; it is never printed or written to disk.
Each response is checked (it must start with the CSV header) and saved as <out>/<SOURCE>_<first day>_<n days>.csv;
files that already exist are skipped, so the script can be re-run. The key's transaction count is checked between
requests and the script waits when it nears the limit (5000 per 10 min).

Usage (key in the environment):
  python -I fetch_firms.py --geo_dir experiments/geo --tag gt --out Datasets/geo_sources/firms/hpwren_fires
"""
import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

API = "https://firms.modaps.eosdis.nasa.gov"
SOURCES = {"MODIS_SP": date(2000, 11, 1), "VIIRS_SNPP_SP": date(2012, 1, 20), "VIIRS_NOAA20_SP": date(2018, 4, 1)}
HEADER = "latitude,longitude,"


def get(url, timeout=180):
    req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def used(key):
    try:
        return int(json.loads(get(f"{API}/mapserver/mapkey_status/?MAP_KEY={key}", 60))["current_transactions"])
    except Exception:
        return -1


def runs(days, max_days):
    """Consecutive-day runs of at most max_days."""
    out, cur = [], []
    for d in sorted(days):
        if cur and ((d - cur[-1]).days != 1 or len(cur) == max_days):
            out.append(cur)
            cur = []
        cur.append(d)
    if cur:
        out.append(cur)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo_dir", required=True)
    ap.add_argument("--tag", default="gt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--margin", type=float, default=0.3, help="degrees added around the fires' box")
    ap.add_argument("--max_days", type=int, default=5)
    ap.add_argument("--limit", type=int, default=4000, help="wait when the key's transaction count exceeds this")
    a = ap.parse_args()
    key = os.environ.get("FIRMS_MAP_KEY", "").strip()
    if not key:
        sys.exit("set FIRMS_MAP_KEY")
    g, out = Path(a.geo_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    with open(g / f"tri_{a.tag}_rect_fires.csv", encoding="utf-8") as fh:
        fires = list(csv.DictReader(fh))
    with open(g / f"val_{a.tag}_rect_matches.csv", encoding="utf-8") as fh:
        matches = list(csv.DictReader(fh))
    lats = [float(f["lat"]) for f in fires] + [float(m["inc_lat"]) for m in matches if m["matched"] == "1"]
    lons = [float(f["lon"]) for f in fires] + [float(m["inc_lon"]) for m in matches if m["matched"] == "1"]
    bbox = [round(min(lons) - a.margin, 2), round(min(lats) - a.margin, 2),
            round(max(lons) + a.margin, 2), round(max(lats) + a.margin, 2)]
    days = set()
    for f in fires:
        d = datetime.fromisoformat(f["t_first"]).date()
        days.update(d + timedelta(k) for k in range(-1, 3))
    print(f"{len(fires)} fires, {len(days)} days needed, box W,S,E,N = {bbox}")

    plan = []
    for src, start in SOURCES.items():
        for r in runs([d for d in days if d >= start], a.max_days):
            plan.append((src, r[0], len(r)))
    print(f"{len(plan)} requests planned")

    n_new = n_rows = 0
    for i, (src, d0, n) in enumerate(plan):
        fn = out / f"{src}_{d0.isoformat()}_{n}.csv"
        if fn.exists():
            continue
        if i % 10 == 0:
            while (u := used(key)) > a.limit:
                print(f"  key at {u} transactions; waiting 60 s", flush=True)
                time.sleep(60)
        url = f"{API}/api/area/csv/{key}/{src}/{','.join(map(str, bbox))}/{n}/{d0.isoformat()}"
        for attempt in range(3):
            try:
                txt = get(url)
                break
            except (urllib.error.URLError, TimeoutError) as e:
                print(f"  {src} {d0} attempt {attempt + 1}: {type(e).__name__}", flush=True)
                time.sleep(20)
        else:
            sys.exit(f"failed: {src} {d0}")
        if not txt.startswith(HEADER):
            sys.exit(f"unexpected answer for {src} {d0} ({n} days): {txt[:200]!r}")
        fn.write_text(txt, encoding="utf-8")
        n_new += 1
        n_rows += max(0, txt.count("\n") - 1)
        if n_new % 20 == 0:
            print(f"  {i + 1}/{len(plan)} done", flush=True)

    info = dict(fetched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                service=f"{API}/api/area/csv/<MAP_KEY>/<SOURCE>/<W,S,E,N>/<DAY_RANGE>/<DATE>",
                map_key="not recorded", sources=list(SOURCES), bbox_wsen=bbox, n_requests=len(plan),
                fires=f"tri_{a.tag}_rect_fires.csv: days D-1..D+2 around each fire's first image (UTC)",
                times="acq_date/acq_time are UTC")
    (out / "FETCH_INFO.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"new files {n_new} ({n_rows} hotspot rows); key now at {used(key)} transactions -> {out}")


if __name__ == "__main__":
    main()
